"""Source adapters and the common chronological chunk envelope."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.cleaner import OHLCVBar


@dataclass
class ChunkResult:
    """One chronologically ordered unit of work emitted by a source adapter."""

    chunk_id: str
    bars: list[OHLCVBar] = field(default_factory=list)
    status: str = "DONE"

    def __post_init__(self) -> None:
        if self.status not in {"DONE", "NO_DATA", "SKIPPED"}:
            raise ValueError(f"Unsupported chunk status: {self.status!r}")

    @property
    def skipped(self) -> bool:
        return self.status == "SKIPPED"

    @property
    def empty(self) -> bool:
        return self.status == "NO_DATA"


__all__ = ["ChunkResult"]
