"""Shared deterministic vetting result schemas with stable metric IDs.

Every vetting check returns a `CheckResult` whose `metrics` dictionary uses
stable flat keys so Phase 4b's `SkepticPacket` can perform machine-checked
numeric citation verification (`metrics.<check_name>.<metric_key>`).
"""

from __future__ import annotations

from typing import Literal, Sequence

from pydantic import BaseModel, Field

CheckStatus = Literal["PASS", "WARN", "FAIL"]
MetricValue = float | int | str | bool | None


class CheckResult(BaseModel):
    """Deterministic output of a single adversarial vetting check."""

    name: str = Field(description="Stable snake_case identifier for this check.")
    status: CheckStatus = Field(description="Deterministic outcome: PASS, WARN, or FAIL.")
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Normalized pass score in [0, 1] (1.0 = clean pass, 0.0 = hard fail).",
    )
    metrics: dict[str, MetricValue] = Field(
        default_factory=dict,
        description="Flat numeric/categorical metrics for machine-checked citations.",
    )
    explanation: str = Field(
        description="Concise human- and agent-readable justification of the status."
    )


def aggregate_status(results: Sequence[CheckResult]) -> CheckStatus:
    """Return the strictest status across a sequence of checks (FAIL > WARN > PASS)."""
    if any(r.status == "FAIL" for r in results):
        return "FAIL"
    if any(r.status == "WARN" for r in results):
        return "WARN"
    return "PASS"
