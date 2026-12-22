from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .service import BrowserAutomationService

__all__ = ["BrowserAutomationService"]


def __getattr__(name: str):
    """Load the browser service only when its public export is requested."""
    if name == "BrowserAutomationService":
        from .service import BrowserAutomationService

        globals()[name] = BrowserAutomationService
        return BrowserAutomationService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
