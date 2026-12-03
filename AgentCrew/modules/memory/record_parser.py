"""Deterministic source-preserving XML unit derivation; no model extraction."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from xml.etree import ElementTree

from .resources import SCHEME, canonical_uri, resource_id
from .types import (
    MemoryRecord,
    MemoryResource,
    ParsedMemory,
    ResourceEntityLink,
    RetrievalUnit,
)

MAX_DOCUMENT_CHARACTERS = 1_000_000
MAX_INDEX_CHARACTERS = 100_000
MAX_UNITS = 512
_WORD_CHAR = re.compile(r"\w")
_URL_STOPS = frozenset("<>\"'")


def normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def checksum(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _is_word_char(char: str) -> bool:
    return _WORD_CHAR.fullmatch(char) is not None


def _is_word_boundary(text: str, index: int) -> bool:
    left_is_word = index > 0 and _is_word_char(text[index - 1])
    right_is_word = index < len(text) and _is_word_char(text[index])
    return left_is_word != right_is_word


def _is_path_char(char: str) -> bool:
    return char in ".-" or _is_word_char(char)


def _word_run_end(text: str, index: int) -> int:
    cursor = index
    length = len(text)
    while cursor < length and _is_word_char(text[cursor]):
        cursor += 1
    return cursor


def _match_url(text: str, index: int) -> int | None:
    if text.startswith("https://", index):
        cursor = index + len("https://")
    elif text.startswith("http://", index):
        cursor = index + len("http://")
    else:
        return None
    length = len(text)
    if cursor >= length or text[cursor].isspace() or text[cursor] in _URL_STOPS:
        return None
    while (
        cursor < length
        and not text[cursor].isspace()
        and text[cursor] not in _URL_STOPS
    ):
        cursor += 1
    return cursor


def _path_match_ends(text: str) -> list[int]:
    """Longest path-like match end at each index, or -1. Linear in len(text)."""
    length = len(text)
    ends = [-1] * length
    index = 0
    while index < length:
        if text[index] != "/" and not _is_path_char(text[index]):
            index += 1
            continue
        region_start = index
        while index < length and (text[index] == "/" or _is_path_char(text[index])):
            index += 1
        _fill_path_region(text, region_start, index, ends)
    return ends


def _fill_path_region(
    text: str, region_start: int, region_end: int, ends: list[int]
) -> None:
    segments: list[tuple[int, int]] = []
    index = region_start
    while index < region_end:
        if text[index] == "/":
            index += 1
            continue
        segment_start = index
        while index < region_end and text[index] != "/":
            index += 1
        segments.append((segment_start, index))
    if len(segments) < 2:
        return
    chain_end = [-1] * len(segments)
    for segment_index in range(len(segments) - 2, -1, -1):
        segment_end = segments[segment_index][1]
        next_start = segments[segment_index + 1][0]
        if next_start != segment_end + 1 or text[segment_end] != "/":
            continue
        further = chain_end[segment_index + 1]
        chain_end[segment_index] = (
            further if further != -1 else segments[segment_index + 1][1]
        )
    for segment_index, (segment_start, segment_end) in enumerate(segments):
        match_end = chain_end[segment_index]
        if match_end == -1:
            continue
        for position in range(segment_start, segment_end):
            ends[position] = match_end
        slash_at = segment_start - 1
        if slash_at >= region_start and text[slash_at] == "/":
            ends[slash_at] = match_end


def _match_identifier(text: str, index: int) -> int | None:
    length = len(text)
    if (
        index >= length
        or not _is_word_boundary(text, index)
        or not _is_word_char(text[index])
    ):
        return None
    cursor = _word_run_end(text, index)
    matched = "_" in text[index + 1 : cursor - 1]
    while (
        cursor + 1 < length
        and text[cursor] in ".-"
        and _is_word_char(text[cursor + 1])
    ):
        cursor = _word_run_end(text, cursor + 1)
        matched = True
    if not matched:
        return None
    return cursor


def _match_caps(text: str, index: int) -> int | None:
    length = len(text)
    if index >= length or not _is_word_boundary(text, index):
        return None
    if not ("A" <= text[index] <= "Z"):
        return None
    cursor = index + 1
    while cursor < length and (
        "A" <= text[cursor] <= "Z" or "0" <= text[cursor] <= "9"
    ):
        cursor += 1
    if cursor - index < 2 or not _is_word_boundary(text, cursor):
        return None
    return cursor


def _iter_technical_identifiers(text: str):
    """Yield URL, path, dotted/underscored, and ALL-CAPS tokens in one linear pass."""
    path_ends = _path_match_ends(text)
    length = len(text)
    index = 0
    while index < length:
        end = _match_url(text, index)
        if end is None and path_ends[index] != -1:
            end = path_ends[index]
        if end is None:
            end = _match_identifier(text, index)
        if end is None:
            end = _match_caps(text, index)
        if end is not None and end > index:
            yield text[index:end]
            index = end
            continue
        index += 1


def _identifiers(text: str) -> tuple[str, ...]:
    values = (value.rstrip(".,;:!?)") for value in _iter_technical_identifiers(text))
    return tuple(dict.fromkeys(value for value in values if value))


def derive_memory_units(record: MemoryRecord) -> ParsedMemory:
    """Keep invalid/oversized source verbatim in its parent and index a fallback."""
    warnings: list[str] = []
    fields: list[tuple[str, str, str, tuple[str, ...], tuple[str, ...]]] = []
    structured: dict[str, list[str]] = {}
    resource_nodes = []
    entity_counts = {}
    try:
        if len(record.document) > MAX_DOCUMENT_CHARACTERS:
            raise ValueError("document_size_limit")
        if re.search(r"<!\s*(DOCTYPE|ENTITY)\b", record.document, re.IGNORECASE):
            raise ValueError("xml_declaration_rejected")
        root = ElementTree.fromstring(record.document)
        if root.tag != "MEMORY":
            raise ValueError("unexpected_xml_root")
        preferred_kind = record.kinds[0] if record.kinds else None
        mapping = (
            ("HEAD", "headline"),
            ("FLOW/INTENT", "episode"),
            ("FLOW/EXPLORATION", "episode"),
            ("FLOW/OUTCOME", preferred_kind or "outcome"),
            ("INSIGHTS/INSIGHT", preferred_kind or "fact"),
            ("CONVERSATION_NOTES/NOTE", preferred_kind or "note"),
            ("ENTITIES/ENTITY", "entity"),
            ("DOMAINS/DOMAIN", "tag"),
            ("RESOURCES/RESOURCE", "resource"),
        )
        for source_field, kind in mapping:
            for node in root.findall(source_field):
                if kind == "resource":
                    uri = canonical_uri(
                        node.get("uri") or (node.text or "").strip(), cwd=record.cwd
                    )
                    if uri is None:
                        warnings.append("unparseable_resource_uri")
                        text = " ".join(" ".join(node.itertext()).split())
                    else:
                        text = uri
                        resource_nodes.append((uri, node))
                else:
                    text = " ".join(" ".join(node.itertext()).split())
                if not text:
                    continue
                entities: tuple[str, ...] = ()
                tags: tuple[str, ...] = ()
                if kind == "entity":
                    name = node.findtext("NAME") or text
                    entities = (name.strip(),)
                    key = normalize_text(name)
                    entity_counts[key] = entity_counts.get(key, 0) + 1
                elif kind == "tag":
                    tags = (text,)
                fields.append((source_field, kind, text, entities, tags))
                structured.setdefault(source_field, []).append(text)
        if not fields:
            raise ValueError("no_supported_xml_fields")
    except ElementTree.ParseError:
        warnings.append("malformed_xml_fallback")
    except ValueError as error:
        warnings.append(str(error))
    if any(warning != "unparseable_resource_uri" for warning in warnings):
        resource_nodes = []
        fields = [("BODY", "body", record.document, (), ())]
        structured = {}
    units = []
    seen = set()
    for source_field, kind, text, entities, tags in fields:
        if len(units) >= MAX_UNITS:
            warnings.append("retrieval_unit_limit_reached")
            break
        if len(text) > MAX_INDEX_CHARACTERS:
            text = text[:MAX_INDEX_CHARACTERS]
            warnings.append("indexed_text_truncated")
        digest = checksum(text if kind == "resource" else normalize_text(text))
        identity = (source_field, digest)
        if identity in seen:
            continue
        seen.add(identity)
        unit_id = checksum(json.dumps([record.id, source_field, digest]))
        units.append(
            RetrievalUnit(
                id=unit_id,
                memory_id=record.id,
                kind=kind,
                source_field=source_field,
                text=text,
                ordinal=len(units),
                checksum=digest,
                entities=tuple(dict.fromkeys((*entities, *_identifiers(text))))
                if kind != "resource"
                else (),
                tags=tags,
            )
        )
    resources = {}
    links = set()
    entity_units = {}
    for unit in units:
        if unit.kind == "entity" and unit.entities:
            entity_units.setdefault(normalize_text(unit.entities[0]), []).append(
                unit.id
            )
    resource_units = {unit.text: unit.id for unit in units if unit.kind == "resource"}
    for uri, node in resource_nodes:
        if uri not in resource_units:
            warnings.append("resource_unit_missing")
            continue
        identifier = resource_id(uri)
        resources.setdefault(
            identifier,
            MemoryResource(
                identifier,
                resource_units[uri],
                uri,
                uri,
                uri.split(":", 1)[0].lower() if SCHEME.match(uri) else "",
                node.get("name", "")[:256] or None,
            ),
        )
        for ref in node.findall("ENTITY_REF"):
            key = normalize_text(ref.text or "")
            matches = entity_units.get(key, [])
            relation = ref.get("relation", "")
            if (
                len(matches) != 1
                or entity_counts.get(key) != 1
                or not relation
                or len(relation) > 128
            ):
                warnings.append("unsafe_resource_entity_link")
                continue
            links.add(ResourceEntityLink(identifier, matches[0], relation))
    return ParsedMemory(
        resources=tuple(resources.values()),
        resource_links=tuple(
            sorted(
                links,
                key=lambda link: (link.resource_id, link.entity_unit_id, link.relation),
            )
        ),
        units=tuple(units),
        structured_json=json.dumps(structured, ensure_ascii=False, sort_keys=True)
        if structured
        else None,
        warnings=tuple(dict.fromkeys(warnings)),
    )
