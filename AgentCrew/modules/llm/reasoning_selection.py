"""Typed reasoning-effort selection value objects and shared provider adapter.

Reasoning precedence (highest first):

1. ``USER_SWITCH`` — runtime force switch via ``/think`` (assigned at runtime)
2. ``RUNTIME_ARGS`` — explicit ``--reason-effort`` runtime argument
3. ``AGENT_CONFIG`` — ``reason_effort`` in the selected agent configuration
4. ``MODEL_DEFAULT`` — the selected model's ``default_reasoning``

There is deliberately no environment or last-used reasoning layer: reasoning
is a per-run, per-agent control and is never persisted.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from AgentCrew.modules.llm.base import BaseLLMService

REASONING_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh")

#: Canonical level -> Anthropic-family token budget (shared with ACP).
ANTHROPIC_REASONING_BUDGETS = {
    "none": "0",
    "minimal": "1024",
    "low": "2048",
    "medium": "4096",
    "high": "8192",
    "xhigh": "16384",
}

#: Providers/services that expect a numeric Anthropic-style thinking budget.
ANTHROPIC_PROVIDER_NAMES = ("claude", "opencode_anthropic", "commandcode_anthropic")


class ReasoningSource(str, Enum):
    """Where the effective reasoning selection came from."""

    USER_SWITCH = "user_switch"
    RUNTIME_ARGS = "runtime_args"
    AGENT_CONFIG = "agent_config"
    MODEL_DEFAULT = "model_default"
    DELEGATED_AGENT = "delegated_agent"
    DELEGATED_GLOBAL = "delegated_global"
    SOURCE_AGENT = "source_agent"


@dataclass(frozen=True)
class ReasoningSelection:
    """Effective reasoning selection for a service or agent."""

    level: str | None
    source: ReasoningSource

    @property
    def is_forced(self) -> bool:
        """True when the selection survives a config reload."""
        return self.source in {
            ReasoningSource.USER_SWITCH,
            ReasoningSource.RUNTIME_ARGS,
        }

    @property
    def is_explicit(self) -> bool:
        """True when a user/config level (not a model default) is requested."""
        return self.source is not ReasoningSource.MODEL_DEFAULT


def validate_reason_effort(value: str | None) -> str | None:
    """Validate a canonical reasoning level, returning None for absent values."""
    if value is None:
        return None
    if value not in REASONING_LEVELS:
        raise ValueError(
            f"Invalid reason_effort '{value}'. Must be one of: "
            + ", ".join(REASONING_LEVELS)
        )
    return value


def resolve_reasoning_selection(
    explicit_reason_effort: str | None,
    agent_reason_effort: str | None,
    model_default_reasoning: str | None,
) -> ReasoningSelection:
    """Resolve the effective reasoning level exactly once.

    Precedence: explicit CLI effort > agent config effort > model default.
    """
    if explicit_reason_effort:
        return ReasoningSelection(explicit_reason_effort, ReasoningSource.RUNTIME_ARGS)
    if agent_reason_effort:
        return ReasoningSelection(agent_reason_effort, ReasoningSource.AGENT_CONFIG)
    if model_default_reasoning:
        return ReasoningSelection(
            model_default_reasoning, ReasoningSource.MODEL_DEFAULT
        )
    return ReasoningSelection(None, ReasoningSource.MODEL_DEFAULT)


def adapt_reason_effort(service: BaseLLMService, level: str) -> str:
    """Map a canonical reasoning level to a provider-specific value.

    Anthropic-family services expect a numeric token budget; all other
    providers receive the canonical name and may reject unsupported values
    through their existing ``set_think`` behavior.
    """
    provider_name = getattr(service, "provider_name", "")
    class_name = service.__class__.__name__.lower()
    if level in ANTHROPIC_REASONING_BUDGETS and (
        provider_name in ANTHROPIC_PROVIDER_NAMES or "anthropic" in class_name
    ):
        return ANTHROPIC_REASONING_BUDGETS[level]
    return level


def default_reasoning_for_service(service: BaseLLMService) -> str | None:
    """Return the selected model's default reasoning, or None when unset/raw."""
    from AgentCrew.modules.llm.model_registry import ModelRegistry

    model_id = f"{service.provider_name}/{service.model}"
    model = ModelRegistry.get_instance().get_model(model_id)
    if model is None:
        return None
    return model.default_reasoning


def apply_reasoning_to_service(
    service: BaseLLMService | None,
    level: str | None,
    *,
    explicit: bool = False,
) -> bool:
    """Apply a canonical reasoning level to a service via ``set_think``.

    Returns True when applied (or already disabled). Explicit selections and
    services declaring ``strict_reasoning_selection`` propagate unsupported
    levels as ``ValueError``; other services preserve lenient fallback.
    """
    if service is None:
        return False
    if level is None and getattr(service, "allow_unconfigured_reasoning", False):
        service.reasoning_effort = None
        return True
    value = adapt_reason_effort(service, level or "none")
    strict = explicit or getattr(service, "strict_reasoning_selection", False)
    try:
        applied = bool(service.set_think(value))
    except ValueError:
        if strict:
            raise
        return False
    if not applied and strict:
        raise ValueError(
            f"Reasoning effort '{level}' is not supported by the selected model."
        )
    return True


def apply_startup_reasoning(
    service: BaseLLMService,
    selection: ReasoningSelection,
) -> ReasoningSelection:
    """Apply startup reasoning, falling back only to the selected model's default.

    Keep supported CLI/config selections unchanged. If the provider rejects an
    override, return the effective model-default selection so agent lifecycle
    code does not retain the rejected override. An absent default follows the
    service's existing unconfigured/disabled reasoning semantics.
    """
    try:
        apply_reasoning_to_service(
            service, selection.level, explicit=selection.is_explicit
        )
        return selection
    except ValueError:
        if not selection.is_explicit:
            raise

    fallback = ReasoningSelection(
        default_reasoning_for_service(service), ReasoningSource.MODEL_DEFAULT
    )
    apply_reasoning_to_service(service, fallback.level, explicit=False)
    return fallback


#: Session command levels. ``minimal`` and numeric budgets stay /think-only.
DELEGATED_COMMAND_LEVELS = ("none", "low", "medium", "high", "xhigh")
DELEGATED_COMMANDS = ("/think_delegated", "/think_delegate")
_DELEGATED_SOURCE_LABELS = {
    ReasoningSource.AGENT_CONFIG: "agent config",
    ReasoningSource.SOURCE_AGENT: "source agent",
    ReasoningSource.MODEL_DEFAULT: "model default",
}


def match_delegated_command(text: str) -> str | None:
    """Return the delegated command prefix when ``text`` is that command.

    The longer name is matched first. A trailing boundary is required so
    ``/think_delegatedfoo`` is not treated as the command.
    """
    if not text:
        return None
    lowered = text.lower()
    for prefix in DELEGATED_COMMANDS:
        if lowered == prefix or lowered.startswith((prefix + " ", prefix + "\t")):
            return prefix
    return None


def is_think_delegated_command(user_input: str) -> bool:
    """True when input is ``/think_delegated`` or the ``/think_delegate`` alias."""
    return match_delegated_command(user_input) is not None


def split_think_delegated_command(
    user_input: str,
) -> tuple[str | None, str | None] | None:
    """Split a delegated command into ``(level, agent_name)``.

    ``(None, None)`` means show the current session state. The agent name is
    the remainder of the line, so multi-word names are preserved. Returns
    None when the input is not this command.
    """
    prefix = match_delegated_command(user_input)
    if prefix is None:
        return None
    rest = user_input[len(prefix) :].strip()
    if not rest:
        return None, None
    level, _, agent_name = rest.partition(" ")
    return level, agent_name.strip() or None


def _canonical_level(value: Any) -> str | None:
    if isinstance(value, str) and value in REASONING_LEVELS:
        return value
    return None


def _catalog_level(value: Any) -> str | None:
    """Accept a catalog or live level, but never a numeric thinking budget."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or text.lstrip("-").isdigit():
        return None
    return text


def source_live_reasoning_level(source_agent: Any) -> str | None:
    """Return the source agent's live level, skipping Cursor and budgets.

    ``reasoning_selection.level`` wins when set. Otherwise
    ``llm.reasoning_effort`` is used only when it is a canonical level.
    """
    from AgentCrew.modules.agents.local_agent import LocalAgent

    if not isinstance(source_agent, LocalAgent):
        return None
    selection = source_agent.reasoning_selection
    if selection is not None and selection.level:
        return _catalog_level(selection.level)
    llm = source_agent.llm
    effort = getattr(llm, "reasoning_effort", None) if llm is not None else None
    return _canonical_level(effort)


def delegated_reasoning_candidates(
    *,
    per_agent_override: str | None = None,
    global_override: str | None = None,
    configured_reason_effort: str | None = None,
    source_live_level: str | None = None,
    model_default_reasoning: str | None = None,
) -> list[tuple[str, ReasoningSource]]:
    """Return delegated reasoning candidates, highest precedence first."""
    ordered = (
        (_canonical_level(per_agent_override), ReasoningSource.DELEGATED_AGENT),
        (_canonical_level(global_override), ReasoningSource.DELEGATED_GLOBAL),
        (_canonical_level(configured_reason_effort), ReasoningSource.AGENT_CONFIG),
        (_catalog_level(source_live_level), ReasoningSource.SOURCE_AGENT),
        (_catalog_level(model_default_reasoning), ReasoningSource.MODEL_DEFAULT),
    )
    return [(level, source) for level, source in ordered if level]


def resolve_delegated_default(
    *,
    configured_reason_effort: str | None,
    source_agent: Any,
    model_default_reasoning: str | None,
) -> tuple[str | None, ReasoningSource | None]:
    """Resolve steps 3-6 of the delegated chain, ignoring session overrides."""
    candidates = delegated_reasoning_candidates(
        configured_reason_effort=configured_reason_effort,
        source_live_level=source_live_reasoning_level(source_agent),
        model_default_reasoning=model_default_reasoning,
    )
    if not candidates:
        return None, None
    return candidates[0]


def apply_delegated_reasoning_chain(
    service: BaseLLMService | None,
    candidates: list[tuple[str, ReasoningSource]],
    *,
    agent_name: str = "unknown",
) -> ReasoningSelection | None:
    """Apply the first accepted candidate. Never raises.

    An explicit override rejected by the model is logged and the next
    candidate is tried. An empty chain leaves reasoning unconfigured.
    """
    if service is None:
        return None
    for level, source in candidates:
        rejection: BaseException | None = None
        try:
            applied = apply_reasoning_to_service(service, level, explicit=True)
        except Exception as exc:
            applied = False
            rejection = exc
        if applied:
            return ReasoningSelection(level, source)
        if source is ReasoningSource.MODEL_DEFAULT:
            logger.debug(
                "Delegated model default '{}' was rejected for agent '{}'",
                level,
                agent_name,
            )
            continue
        logger.warning(
            "Delegated reasoning level '{}' ({}) was rejected for agent '{}'; "
            "continuing with the next default{}",
            level,
            source.value,
            agent_name,
            f": {rejection}" if rejection else "",
        )
    return None


def _model_default_for_service(service: BaseLLMService | None) -> str | None:
    if service is None:
        return None
    try:
        return default_reasoning_for_service(service)
    except Exception:
        logger.debug(
            "Could not read delegated model default for '{}'",
            getattr(service, "model", "unknown"),
        )
        return None


def apply_delegated_clone_reasoning(
    service: BaseLLMService | None,
    *,
    agent_manager: Any,
    target_agent: Any,
    source_agent: Any,
) -> ReasoningSelection | None:
    """Resolve and apply reasoning for one delegated local clone.

    Precedence: per-agent override, global override, the target's configured
    ``reason_effort``, the source agent's live level, then the target model's
    catalog default. Never fails the caller when a level cannot be applied.
    """
    try:
        overrides = getattr(agent_manager, "delegated_reasoning_agent_overrides", {})
        name = getattr(target_agent, "name", None)
        per_agent = overrides.get(name) if isinstance(overrides, dict) else None
        candidates = delegated_reasoning_candidates(
            per_agent_override=per_agent,
            global_override=getattr(
                agent_manager, "delegated_reasoning_override", None
            ),
            configured_reason_effort=getattr(
                target_agent, "configured_reason_effort", None
            ),
            source_live_level=source_live_reasoning_level(source_agent),
            model_default_reasoning=_model_default_for_service(service),
        )
        return apply_delegated_reasoning_chain(
            service,
            candidates,
            agent_name=str(name or "unknown"),
        )
    except Exception:
        logger.warning(
            "Delegated reasoning could not be resolved for agent '{}'; "
            "leaving it unconfigured",
            getattr(target_agent, "name", "unknown"),
        )
        return None


def format_delegated_reasoning_status(
    agent_manager: Any,
    source_agent: Any,
) -> str:
    """Show session overrides and each local target's resolved default."""
    from AgentCrew.modules.agents.local_agent import LocalAgent

    global_override = getattr(agent_manager, "delegated_reasoning_override", None)
    raw_overrides = getattr(agent_manager, "delegated_reasoning_agent_overrides", {})
    overrides = dict(raw_overrides or {})
    lines = [
        "Delegated reasoning (session only):",
        f"  Global override: {global_override or 'unset'}",
    ]
    if overrides:
        lines.append("  Per-agent overrides:")
        for name in sorted(overrides):
            lines.append(f"    {name}: {overrides[name]}")
    else:
        lines.append("  Per-agent overrides: none")
    lines.append("  Resolved default for local delegation targets:")
    agents = getattr(agent_manager, "agents", {}) or {}
    targets = [
        (name, agent)
        for name, agent in agents.items()
        if isinstance(agent, LocalAgent)
    ]
    if not targets:
        lines.append("    (none)")
    for name, agent in sorted(targets, key=lambda item: item[0]):
        level, source = resolve_delegated_default(
            configured_reason_effort=getattr(agent, "configured_reason_effort", None),
            source_agent=source_agent,
            model_default_reasoning=_model_default_for_service(
                getattr(agent, "llm", None)
            ),
        )
        if level is None:
            lines.append(f"    {name}: unset")
            continue
        label = _DELEGATED_SOURCE_LABELS.get(source, getattr(source, "value", ""))
        lines.append(f"    {name}: {level} ({label})")
    lines.append("Usage: /think_delegated [none|low|medium|high|xhigh] [agent]")
    return "\n".join(lines)


def _split_level_argument(remainder: str) -> tuple[str, str]:
    for separator in (" ", "\t"):
        if separator in remainder:
            level, _, agent_partial = remainder.partition(separator)
            return level, agent_partial
    return remainder, ""


def think_argument_completions(
    text: str,
    local_agent_names: list[str],
) -> list[str] | None:
    """Complete ``/think`` and delegated-command arguments.

    Returns None while the user is still typing the command name. Delegated
    prefixes are matched before ``/think``. Levels are only the five session
    levels; agent names are offered only after a valid delegated level.
    """
    prefix = match_delegated_command(text)
    if prefix is not None:
        if text.lower() == prefix:
            return None
        remainder = text[len(prefix) :].lstrip(" \t")
        level, agent_partial = _split_level_argument(remainder)
        if agent_partial == "" and " " not in remainder and "\t" not in remainder:
            return [
                item for item in DELEGATED_COMMAND_LEVELS if item.startswith(level)
            ]
        if level not in DELEGATED_COMMAND_LEVELS:
            return []
        return [name for name in local_agent_names if name.startswith(agent_partial)]
    lowered = text.lower()
    if lowered == "/think":
        return None
    if lowered.startswith(("/think ", "/think\t")):
        remainder = text[len("/think") :].lstrip(" \t")
        if any(char.isspace() for char in remainder):
            return []
        return [
            item
            for item in DELEGATED_COMMAND_LEVELS
            if item.startswith(remainder)
        ]
    return None


def think_completion_replacement_start(text: str) -> int | None:
    """Return the index of the argument token being completed, if any."""
    prefix = match_delegated_command(text)
    if prefix is not None and text.lower() != prefix:
        body = text[len(prefix) :]
        stripped = body.lstrip(" \t")
        argument_at = len(prefix) + len(body) - len(stripped)
        if not any(char.isspace() for char in stripped):
            return argument_at
        level, agent_partial = _split_level_argument(stripped)
        if level not in DELEGATED_COMMAND_LEVELS:
            return None
        return len(text) - len(agent_partial)
    if text.lower().startswith(("/think ", "/think\t")):
        body = text[len("/think") :]
        stripped = body.lstrip(" \t")
        if any(char.isspace() for char in stripped):
            return None
        return len("/think") + len(body) - len(stripped)
    return None


def local_delegation_target_names(agent_manager: Any) -> list[str]:
    """Sorted names of local agents that can receive delegated reasoning."""
    from AgentCrew.modules.agents.local_agent import LocalAgent

    agents = getattr(agent_manager, "agents", {}) or {}
    return sorted(
        name for name, agent in agents.items() if isinstance(agent, LocalAgent)
    )
