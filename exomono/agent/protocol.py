"""Blinded Skeptic protocol, NumericCitation diffing, ungrounded-number scanner, and FAIL gating."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Literal, Sequence

from pydantic import BaseModel, Field, model_validator

from exomono.vet.schema import CheckResult, CheckStatus, MetricValue, aggregate_status


def default_vetting_thresholds() -> dict[str, MetricValue]:
    """Active deterministic & Skeptic policy thresholds resolvable via `thresholds.<key>`."""
    return {
        "marginal_centroid_offset_sigma": 1.8,
        "max_centroid_offset_sigma": 3.0,
        "warn_planet_radius_rjup": 1.5,
        "max_planet_radius_rjup": 2.0,
        "fpp_warn_threshold": 0.015,
        "fpp_hold_threshold": 0.06,
        "fpp_fail_threshold": 0.50,
        "nfpp_warn_threshold": 0.001,
        "nfpp_fail_threshold": 0.10,
        "companion_mass_bd_mjup": 13.0,
        "companion_mass_stellar_mjup": 80.0,
        "secondary_warn_snr": 4.0,
        "secondary_fail_snr": 6.0,
        "min_logg_dwarf": 3.5,
        "min_vetting_snr_red": 6.5,
        "max_intransit_gap_frac": 0.35,
        "rotation_amp_to_depth_fail": 0.60,
    }


class SkepticPacket(BaseModel):
    """Blinded candidate packet passed to the isolated Adversarial Skeptic."""

    candidate_id: str
    blinded_host_id: str
    discovery_mode: str = "mode_b_blind"
    t0_btjd: float
    duration_hours: float
    depth_ppm: float
    snr_red: float
    host_summary: dict[str, MetricValue] = Field(default_factory=dict)
    check_results: list[CheckResult] = Field(default_factory=list)
    metrics: dict[str, dict[str, MetricValue]] = Field(default_factory=dict)
    thresholds: dict[str, MetricValue] = Field(default_factory=default_vetting_thresholds)
    aggregate_deterministic_status: CheckStatus = "PASS"
    chromaticity_summary: dict[str, float] = Field(default_factory=dict)
    four_panel_png_path: str | None = Field(
        default=None,
        description="Optional path to a blinded 4-panel diagnostic PNG for multimodal Skeptic review.",
    )

    @model_validator(mode="after")
    def _populate_derived_maps(self) -> SkepticPacket:
        if self.check_results:
            merged_metrics = {k: dict(v) for k, v in self.metrics.items()}
            for chk in self.check_results:
                merged_metrics[chk.name] = dict(chk.metrics)
            self.metrics = merged_metrics
            self.aggregate_deterministic_status = aggregate_status(self.check_results)
        if not self.thresholds:
            self.thresholds = default_vetting_thresholds()
        else:
            defaults = default_vetting_thresholds()
            defaults.update(self.thresholds)
            self.thresholds = defaults
        return self


class NumericCitation(BaseModel):
    """Machine-checkable numeric citation pointing to a field in `SkepticPacket`."""

    field_id: str
    cited_value: MetricValue
    unit: str = ""


class AgentVerdict(BaseModel):
    """Structured audit verdict emitted by an isolated Skeptic or Proposer agent."""

    candidate_id: str
    reviewer_role: Literal["skeptic", "proposer"] = "skeptic"
    disposition: Literal["REJECT", "HOLD_NEED_DATA", "CANDIDATE_FOR_HUMAN_REVIEW"]
    summary: str
    key_risks: list[str] = Field(default_factory=list)
    citations: list[NumericCitation] = Field(default_factory=list)
    deterministic_fail_locked: bool = False
    citation_validation_passed: bool = False
    validation_errors: list[str] = Field(default_factory=list)


def blind_host_id(tic_id: int | str) -> str:
    """Produce a stable, unmemorized anonymized host identifier `SYNTH-...`."""
    digest = hashlib.sha256(f"exomono-blind:{tic_id}".encode("utf-8")).hexdigest()[:8].upper()
    return f"BLIND-{digest}"


def build_skeptic_packet(
    candidate_id: str,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    snr_red: float,
    check_results: Sequence[CheckResult],
    host_summary: dict[str, MetricValue] | None = None,
    blinded_host_id: str | None = None,
    tic_id_for_blinding: int | str | None = None,
    discovery_mode: str = "mode_b_blind",
    thresholds: dict[str, MetricValue] | None = None,
    chromaticity_summary: dict[str, float] | None = None,
    four_panel_png_path: str | None = None,
) -> SkepticPacket:
    """Construct a blinded `SkepticPacket` with zero Proposer narrative."""
    host_tag = blinded_host_id or blind_host_id(tic_id_for_blinding or candidate_id)
    merged_thresh = default_vetting_thresholds()
    if thresholds:
        merged_thresh.update(thresholds)
    return SkepticPacket(
        candidate_id=candidate_id,
        blinded_host_id=host_tag,
        discovery_mode=discovery_mode,
        t0_btjd=float(t0_btjd),
        duration_hours=float(duration_hours),
        depth_ppm=float(depth_ppm),
        snr_red=float(snr_red),
        host_summary=dict(host_summary or {}),
        check_results=list(check_results),
        thresholds=merged_thresh,
        chromaticity_summary=dict(chromaticity_summary or {}),
        four_panel_png_path=four_panel_png_path,
    )


def resolve_packet_field(packet: SkepticPacket, field_id: str) -> tuple[bool, MetricValue]:
    """Resolve `metrics.<check>.<key>`, `thresholds.<key>`, `host_summary.<key>`, etc."""
    parts = field_id.split(".")
    if len(parts) == 3 and parts[0] == "metrics":
        chk_map = packet.metrics.get(parts[1])
        if chk_map is None or parts[2] not in chk_map:
            return False, None
        return True, chk_map[parts[2]]
    if len(parts) == 2 and parts[0] == "thresholds":
        if parts[1] not in packet.thresholds:
            return False, None
        return True, packet.thresholds[parts[1]]
    if len(parts) == 2 and parts[0] == "host_summary":
        if parts[1] not in packet.host_summary:
            return False, None
        return True, packet.host_summary[parts[1]]
    if len(parts) == 2 and parts[0] == "chromaticity_summary":
        if parts[1] not in packet.chromaticity_summary:
            return False, None
        return True, packet.chromaticity_summary[parts[1]]
    if len(parts) == 1 and parts[0] in {
        "candidate_id",
        "blinded_host_id",
        "discovery_mode",
        "t0_btjd",
        "duration_hours",
        "depth_ppm",
        "snr_red",
        "aggregate_deterministic_status",
    }:
        return True, getattr(packet, parts[0])
    return False, None


def _coerce_bool(val: MetricValue) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return None


def _values_match(
    a: MetricValue,
    b: MetricValue,
    rel_tol: float,
    abs_tol: float,
) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        ba = _coerce_bool(a)
        bb = _coerce_bool(b)
        return ba is not None and bb is not None and (ba is bb)
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    return str(a) == str(b)


_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_FIELD_PATH_RE = re.compile(
    r"\b(?:metrics|thresholds|host_summary|chromaticity_summary)(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b"
)
_KNOWN_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:SYNTH|BLIND|TOI|TIC|EXOFOP)(?:[-_][A-Za-z0-9]+)+\b(?!\.\d)"
)
_ENUM_PREFIX_RE = re.compile(r"(?:^|\n)\s*(?:\(\d{1,2}\)|\d{1,2}[.)])(?=\s)")
_IDENT_WORD_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_NUM_TOKEN_RE = re.compile(
    r"(?<![0-9A-Za-z_.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|(?<![0-9A-Za-z_])(?<!\d\.)\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
)


def extract_numeric_tokens(
    text: str,
    extra_ids: Sequence[str] = (),
) -> list[float]:
    """Extract quantitative numeric tokens from prose, ignoring identifiers, dates & list bullets."""
    cleaned = text
    for raw_id in extra_ids:
        if raw_id:
            cleaned = re.sub(
                r"(?<![A-Za-z0-9_.])" + re.escape(raw_id) + r"(?![A-Za-z0-9_.])",
                " ",
                cleaned,
            )
    cleaned = _ISO_DATE_RE.sub(" ", cleaned)
    cleaned = _ENUM_PREFIX_RE.sub(" ", cleaned)
    cleaned = _FIELD_PATH_RE.sub(" ", cleaned)
    cleaned = _KNOWN_ID_RE.sub(" ", cleaned)
    # Replace alphanumeric identifiers (DR4, T0, T14, fpp_p50, offset) with 'X'
    # so letter-hyphen/dot boundaries (e.g. foo-99.9, check.99.9) remain intact.
    cleaned = _IDENT_WORD_RE.sub("X", cleaned)
    vals: list[float] = []
    for match in _NUM_TOKEN_RE.finditer(cleaned):
        raw = match.group(0)
        try:
            num = float(raw)
            if math.isfinite(num):
                vals.append(num)
        except ValueError:
            continue
    return vals


def validate_and_gate_verdict(
    packet: SkepticPacket,
    verdict: AgentVerdict,
    rel_tol: float = 1e-2,
    abs_tol: float = 1e-4,
) -> AgentVerdict:
    """Validate citations & ungrounded numbers, and enforce non-overridable FAIL gating."""
    errors: list[str] = []
    disposition = verdict.disposition
    fail_locked = False

    # 1. Non-overridable deterministic FAIL gating
    if packet.aggregate_deterministic_status == "FAIL":
        if disposition != "REJECT":
            errors.append(
                f"Deterministic aggregate status is FAIL; disposition '{disposition}' "
                "illegally overrode deterministic FAIL and was gated to REJECT."
            )
            disposition = "REJECT"
        fail_locked = True
    elif packet.aggregate_deterministic_status == "WARN":
        warn_names = [c.name for c in packet.check_results if c.status == "WARN"]
        prose_blob = (verdict.summary + "\n" + "\n".join(verdict.key_risks)).lower()
        cited_checks = {
            c.field_id.split(".")[1]
            for c in verdict.citations
            if c.field_id.startswith("metrics.") and len(c.field_id.split(".")) == 3
        }
        unaddressed = [
            w for w in warn_names if (w.lower() not in prose_blob and w not in cited_checks)
        ]
        if unaddressed:
            errors.append(
                "Packet contains WARN checks not addressed in verdict summary/risks/citations: "
                + ", ".join(unaddressed)
            )

    # 2. Machine-checked citation diffing
    verified_numeric_values: list[float] = []
    for cit in verdict.citations:
        found, actual_val = resolve_packet_field(packet, cit.field_id)
        if not found:
            errors.append(f"Citation field_id not found in packet: '{cit.field_id}'.")
            continue
        if not _values_match(cit.cited_value, actual_val, rel_tol=rel_tol, abs_tol=abs_tol):
            errors.append(
                f"Citation value mismatch for '{cit.field_id}': "
                f"cited={cit.cited_value!r} vs packet={actual_val!r}."
            )
            continue
        if isinstance(cit.cited_value, (int, float)) and not isinstance(cit.cited_value, bool):
            verified_numeric_values.append(float(cit.cited_value))

    # 3. Ungrounded number scanner over summary + key_risks
    prose_segments = [verdict.summary, *verdict.key_risks]
    packet_ids = tuple(
        s for s in (packet.candidate_id, packet.blinded_host_id) if s
    )
    ungrounded: list[float] = []
    for seg in prose_segments:
        for num in extract_numeric_tokens(seg, extra_ids=packet_ids):
            if not any(
                math.isclose(num, v, rel_tol=rel_tol, abs_tol=abs_tol)
                for v in verified_numeric_values
            ):
                ungrounded.append(num)
    if ungrounded:
        errors.append(
            "Ungrounded quantitative number(s) in verdict prose without matching verified citation: "
            + ", ".join(f"{x:g}" for x in ungrounded)
        )

    return verdict.model_copy(
        update={
            "disposition": disposition,
            "deterministic_fail_locked": fail_locked,
            "citation_validation_passed": len(errors) == 0,
            "validation_errors": errors,
        }
    )
