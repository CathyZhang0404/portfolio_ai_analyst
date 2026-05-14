"""Source tracking primitives.

Every metric returned by the analyst should be wrapped in a ``Metric`` so
downstream consumers (reports, the Streamlit app, audit logs) can show
*where* each number came from.  This is required by the project spec:
every metric must include ``source_name``, ``source_url`` or ``api_name``,
and ``retrieval_date``.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from typing import Any, Optional


def _utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Metric:
    """A single value plus the provenance of where we got it.

    Attributes
    ----------
    name: human-readable label, e.g. ``"trailing_pe"``.
    value: the actual measured value (number, string, dict, ...).
    source_name: short label for the upstream source, e.g. ``"Yahoo Finance"``.
    source_url: optional URL pointing at the data, when available.
    api_name: optional name of the API/library that produced the value.
    retrieval_date: ISO timestamp of when the value was fetched.
    notes: optional free-form notes (units, caveats, etc.).
    """

    name: str
    value: Any
    source_name: str
    source_url: Optional[str] = None
    api_name: Optional[str] = None
    retrieval_date: str = field(default_factory=_utc_now_iso)
    notes: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        src = self.api_name or self.source_url or self.source_name
        return f"Metric({self.name}={self.value!r} via {src})"


def make_metric(
    name: str,
    value: Any,
    source_name: str,
    source_url: Optional[str] = None,
    api_name: Optional[str] = None,
    notes: Optional[str] = None,
) -> Metric:
    """Convenience builder so callers don't need to import ``Metric`` directly."""
    return Metric(
        name=name,
        value=value,
        source_name=source_name,
        source_url=source_url,
        api_name=api_name,
        notes=notes,
    )
