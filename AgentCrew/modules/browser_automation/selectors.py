"""Shared, side-effect-free semantic selection with fail-closed disambiguation."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from .observations import safe_uuid, sanitize_text, sensitive_values

_FIELDS = {"role", "name", "label", "placeholder", "text"}
_SCOPE_FIELDS = {"role", "name", "text", "element_uuid"}
_MAX_ROWS = 5000
_MAX_QUERY = 1024
_ROLE = re.compile(r"[a-zA-Z][a-zA-Z0-9-]{0,63}\Z")


def _normalized(value: Any) -> str:
    return (
        " ".join(unicodedata.normalize("NFKC", value).split()).casefold()
        if isinstance(value, str)
        else ""
    )


def _validate_constraints(
    selector: Any, fields: set[str], *, scope: bool = False
) -> None:
    if not isinstance(selector, dict) or not selector:
        raise ValueError("Semantic selectors must be non-empty objects")
    allowed = fields | {"exact"} | (set() if scope else {"within"})
    if any(not isinstance(key, str) or key not in allowed for key in selector):
        raise ValueError("Semantic selector contains unsupported fields")
    if not any(field in selector for field in fields):
        raise ValueError("Semantic selector requires identifying fields")
    if "exact" in selector and type(selector["exact"]) is not bool:
        raise ValueError("Semantic selector exact must be boolean")
    for field in fields & selector.keys():
        value = selector[field]
        if (
            not isinstance(value, str)
            or not _normalized(value)
            or len(value) > _MAX_QUERY
        ):
            raise ValueError(
                "Semantic selector fields must be non-empty bounded strings"
            )
        if any(
            unicodedata.category(char) in {"Cc", "Cf", "Cs"} and not char.isspace()
            for char in value
        ):
            raise ValueError(
                "Semantic selector contains unsupported control characters"
            )
        if field == "role" and not _ROLE.fullmatch(value):
            raise ValueError("Semantic selector role must be a role token")
        if field == "element_uuid" and not safe_uuid(value):
            raise ValueError("Semantic scope UUID is invalid")


def validate_selector(selector: Any) -> None:
    """Validate role/name/label/placeholder/text and optional deterministic scope.

    Text constraints combine with AND, with whitespace/Unicode/case normalization.
    A scope independently supports role/name/text/element_uuid and exact. Role-only
    selectors are valid, but still must resolve to exactly one visible control.
    """
    _validate_constraints(selector, _FIELDS)
    if "within" in selector:
        _validate_constraints(selector["within"], _SCOPE_FIELDS, scope=True)


def _matches(row: dict[str, Any], constraints: dict[str, Any], *, exact: bool) -> bool:
    for field, query in constraints.items():
        if field in {"within", "exact"}:
            continue
        value = row.get("uuid" if field == "element_uuid" else field)
        if field == "element_uuid":
            if value != query:
                return False
        elif field == "role" or exact:
            if _normalized(value) != _normalized(query):
                return False
        elif not _normalized(value) or _normalized(query) not in _normalized(value):
            return False
    return True


def _preferred(
    rows: list[dict[str, Any]], constraints: dict[str, Any]
) -> list[dict[str, Any]]:
    exact = [row for row in rows if _matches(row, constraints, exact=True)]
    if exact or constraints.get("exact") is True:
        return exact
    return [row for row in rows if _matches(row, constraints, exact=False)]


def _ambiguity(
    kind: str, rows: list[dict[str, Any]], redactions: tuple[str, ...]
) -> dict[str, Any]:
    candidates = []
    for row in rows[:5]:
        ancestors = row.get("contexts", [])
        ancestor_text = "; ".join(
            context.get("name") or context.get("text") or ""
            for context in (ancestors[:2] if isinstance(ancestors, list) else [])
            if isinstance(context, dict)
            and isinstance(context.get("name") or context.get("text") or "", str)
        )
        context = sanitize_text(
            row.get("context") or ancestor_text or row.get("name") or row.get("text"),
            limit=100,
            redactions=redactions,
        )
        reference = safe_uuid(row.get("uuid")) or "unavailable"
        candidates.append(f"UUID `{reference}` context={context!r}")
    suffix = "; additional matches omitted" if len(rows) > 5 else ""
    return {
        "success": False,
        "error": f"Multiple matching {kind}; refine semantic fields or within.element_uuid. Candidates: "
        + "; ".join(candidates)
        + suffix,
    }


def _scopes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scopes: dict[str, dict[str, Any]] = {}
    unidentified = []
    for row in rows:
        contexts = row.get("contexts", [])
        if not isinstance(contexts, list) or len(contexts) > 32:
            raise ValueError(
                "Semantic scope context is malformed or exceeds the safe bound"
            )
        for context in contexts:
            if not isinstance(context, dict):
                raise TypeError("Semantic scope context is malformed")
            reference = safe_uuid(context.get("uuid"))
            if not reference:
                unidentified.append(context)
                continue
            clean = {"uuid": reference}
            clean.update(
                {
                    key: context[key]
                    for key in ("role", "name", "text")
                    if context.get(key)
                }
            )
            if reference not in scopes:
                scopes[reference] = clean
            else:
                for key in ("role", "name", "text"):
                    if (
                        clean.get(key)
                        and scopes[reference].get(key)
                        and _normalized(clean[key])
                        != _normalized(scopes[reference][key])
                    ):
                        raise ValueError(
                            "Semantic scope identity has inconsistent context; request fresh state"
                        )
                    if clean.get(key):
                        scopes[reference][key] = clean[key]
    return [*scopes.values(), *unidentified]


def resolve_selector(selector: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolve one original row without mutating rows, dispatching, or guessing.

    Rows must be visible and action-kind filtered by the service. Within resolves
    a unique ancestor UUID from contexts before controls are matched. An exact
    normalized conjunction wins over partial conjunctions; duplicate controls
    remain ambiguous. Any extractor truncation prevents a uniqueness claim.
    """
    try:
        validate_selector(selector)
    except ValueError as error:
        return {"success": False, "error": str(error)}
    if (
        not isinstance(rows, list)
        or len(rows) > _MAX_ROWS
        or any(not isinstance(row, dict) for row in rows)
    ):
        return {
            "success": False,
            "error": "Semantic rows are malformed or exceed the safe bound; request fresh state",
        }
    if any(row.get("truncated") is True for row in rows):
        return {
            "success": False,
            "error": "Semantic extraction is truncated; uniqueness cannot be established. Request narrower fresh state or use an observed UUID.",
        }
    candidates = rows
    redactions = sensitive_values(rows)
    if "within" in selector:
        try:
            scopes = _preferred(_scopes(rows), selector["within"])
        except (ValueError, TypeError):
            return {
                "success": False,
                "error": "Semantic scope context is malformed or inconsistent; request fresh state",
            }
        if not scopes:
            return {
                "success": False,
                "error": "No matching semantic scope; request fresh interactive state",
            }
        if len(scopes) != 1:
            return _ambiguity("scopes", scopes, redactions)
        scope_uuid = safe_uuid(scopes[0].get("uuid"))
        if not scope_uuid:
            return {
                "success": False,
                "error": "Matching scope has no public UUID; scope cannot be established safely",
            }
        candidates = [
            row
            for row in rows
            if any(
                context.get("uuid") == scope_uuid for context in row.get("contexts", [])
            )
        ]
    matches = _preferred(candidates, selector)
    if not matches:
        return {
            "success": False,
            "error": "No matching visible element; request fresh interactive state",
        }
    if len(matches) != 1:
        return _ambiguity("elements", matches, redactions)
    if not safe_uuid(matches[0].get("uuid")):
        return {
            "success": False,
            "error": "Matching element has no public UUID; request fresh interactive state",
        }
    return {"success": True, "element": matches[0]}
