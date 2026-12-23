"""Adversarial Skeptic agent backends, rubric loader, and FK-safe DB audit persistence."""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Literal, Protocol

import httpx
import numpy as np

from exomono.agent.protocol import (
    AgentVerdict,
    NumericCitation,
    SkepticPacket,
    resolve_packet_field,
    validate_and_gate_verdict,
)
from exomono.storage import db
from exomono.vet.schema import MetricValue


def load_skeptic_rubric() -> str:
    """Load `prompts/skeptic_rubric.md` from repo tree or Bazel runfiles."""
    candidates = [
        Path(__file__).resolve().parents[2] / "prompts" / "skeptic_rubric.md",
        Path("prompts/skeptic_rubric.md"),
    ]
    for env_key in ("RUNFILES_DIR", "TEST_SRCDIR"):
        base = os.environ.get(env_key)
        if base:
            candidates.append(Path(base) / "_main" / "prompts" / "skeptic_rubric.md")
    for path in candidates:
        if path.exists():
            return path.read_text(encoding="utf-8")
    raise FileNotFoundError("Could not locate prompts/skeptic_rubric.md.")


class SkepticBackend(Protocol):
    """Protocol implemented by deterministic and HTTP LLM Skeptic backends."""

    backend_name: str
    model_id: str
    is_live_llm: bool

    def evaluate(self, packet: SkepticPacket, rubric_text: str) -> AgentVerdict:
        ...


class DeterministicSkepticBackend:
    """Adversarial rule-based/probabilistic Skeptic reading strictly from `SkepticPacket`."""

    backend_name: str = "deterministic_skeptic"
    model_id: str = "exomono-rule-v1"
    is_live_llm: bool = False

    def __init__(self, temperature: float = 0.0, seed: int | None = None) -> None:
        self.temperature = float(max(0.0, temperature))
        self._rng = np.random.default_rng(seed)

    def _cite(
        self,
        packet: SkepticPacket,
        citations: dict[str, NumericCitation],
        field_id: str,
        unit: str = "",
    ) -> MetricValue:
        found, val = resolve_packet_field(packet, field_id)
        if not found:
            return None
        if field_id not in citations:
            citations[field_id] = NumericCitation(
                field_id=field_id,
                cited_value=val,
                unit=unit,
            )
        return val

    def _fmt_num(self, val: MetricValue) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return f"{float(val):.6g}"
        return str(val)

    def evaluate(self, packet: SkepticPacket, rubric_text: str) -> AgentVerdict:
        del rubric_text  # Rubric is audited externally; deterministic rules encode §2 verbatim.
        citations: dict[str, NumericCitation] = {}
        key_risks: list[str] = []

        # Core telemetry citations
        t0_val = self._cite(packet, citations, "t0_btjd", "BTJD")
        dur_val = self._cite(packet, citations, "duration_hours", "hr")
        depth_val = self._cite(packet, citations, "depth_ppm", "ppm")
        snr_val = self._cite(packet, citations, "snr_red", "sigma")

        # Audit any FAIL or WARN check deterministically with exact citations
        fail_checks = [c for c in packet.check_results if c.status == "FAIL"]
        warn_checks = [c for c in packet.check_results if c.status == "WARN"]

        for chk in fail_checks + warn_checks:
            # Pick first informative numeric metric (fallback to string metric)
            picked_key: str | None = None
            for k, v in chk.metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    picked_key = k
                    break
            if picked_key is None and chk.metrics:
                picked_key = next(iter(chk.metrics.keys()))
            if picked_key is not None:
                fid = f"metrics.{chk.name}.{picked_key}"
                cval = self._cite(packet, citations, fid)
                val_txt = self._fmt_num(cval) if isinstance(cval, (int, float)) else str(cval)
                key_risks.append(f"{chk.name} [{chk.status}]: {fid}={val_txt}.")
            else:
                key_risks.append(f"{chk.name} [{chk.status}]: flagged without numeric metric.")

        # Threshold-aware adversarial inspection across independent physical checks
        centroid_sig = self._cite(packet, citations, "metrics.difference_image_centroid.centroid_offset_sigma", "sigma")
        marg_cent = self._cite(packet, citations, "thresholds.marginal_centroid_offset_sigma", "sigma")
        max_cent = self._cite(packet, citations, "thresholds.max_centroid_offset_sigma", "sigma")
        dia_chk = next((c for c in packet.check_results if c.name == "difference_image_centroid"), None)
        centroid_unreliable = False
        if dia_chk is not None and dia_chk.status == "WARN":
            dia_snr = dia_chk.metrics.get("diff_image_snr")
            dia_sat = dia_chk.metrics.get("is_saturated")
            dia_pix = dia_chk.metrics.get("centroid_offset_pix")
            if bool(dia_sat):
                centroid_unreliable = True
            elif isinstance(dia_snr, (int, float)) and float(dia_snr) < 6.0:
                centroid_unreliable = True
            elif (
                isinstance(dia_snr, (int, float))
                and isinstance(dia_pix, (int, float))
                and float(dia_pix) < 1.0
                and float(dia_snr) < 10.0
            ):
                centroid_unreliable = True

        rp_rjup = self._cite(packet, citations, "metrics.transit_fit_morphology.rp_rjup", "R_Jup")
        warn_rp = self._cite(packet, citations, "thresholds.warn_planet_radius_rjup", "R_Jup")
        max_rp = self._cite(packet, citations, "thresholds.max_planet_radius_rjup", "R_Jup")

        fpp_p50 = self._cite(packet, citations, "metrics.fpp_indicative.fpp_p50")
        fpp_warn = self._cite(packet, citations, "thresholds.fpp_warn_threshold")
        fpp_fail = self._cite(packet, citations, "thresholds.fpp_fail_threshold")

        nfpp_p50 = self._cite(packet, citations, "metrics.fpp_indicative.nfpp_p50")
        nfpp_warn = self._cite(packet, citations, "thresholds.nfpp_warn_threshold")

        m_rv = self._cite(packet, citations, "metrics.gaia_epoch_rv.min_implied_mass_mjup", "M_Jup")
        m_star = self._cite(packet, citations, "thresholds.companion_mass_stellar_mjup", "M_Jup")

        n_blends = self._cite(packet, citations, "metrics.gaia_blend_budget.n_capable_blends")
        dilution = self._cite(packet, citations, "metrics.gaia_blend_budget.dilution_factor")

        # Subtle temperature jitter ONLY for borderline risk-decision calibration
        jitter = float(self._rng.normal(0.0, self.temperature)) if self.temperature > 0.0 else 0.0

        # Non-overridable FAIL lock
        if packet.aggregate_deterministic_status == "FAIL" or fail_checks:
            disposition: Literal["REJECT", "HOLD_NEED_DATA", "CANDIDATE_FOR_HUMAN_REVIEW"] = "REJECT"
            summary = (
                f"REJECT: deterministic FAIL triggered ({', '.join(c.name for c in fail_checks)}) "
                f"at T0={self._fmt_num(t0_val)}, depth={self._fmt_num(depth_val)} ppm, "
                f"SNR={self._fmt_num(snr_val)}."
            )
            if not key_risks:
                key_risks.append("Deterministic FAIL gate triggered.")
        else:
            # Check compound borderline FP traps that escaped hard FAIL
            fpp_num = float(fpp_p50) if isinstance(fpp_p50, (int, float)) else 0.0
            nfpp_num = float(nfpp_p50) if isinstance(nfpp_p50, (int, float)) else 0.0
            raw_cent_num = float(centroid_sig) if isinstance(centroid_sig, (int, float)) else 0.0
            # Never feed WARN-downgraded unreliable/saturated/low-SNR centroid offsets
            # into hard/hold centroid rules.
            cent_num = 0.0 if centroid_unreliable else raw_cent_num
            marg_cent_thresh = float(marg_cent) if isinstance(marg_cent, (int, float)) else 1.8
            rp_num = float(rp_rjup) if isinstance(rp_rjup, (int, float)) else 0.8
            blends_num = int(n_blends) if isinstance(n_blends, (int, float)) else 0

            # Compound borderline risk score: separates real clean/marginal giants from FP traps.
            # Note: nfpp in [0.02, 0.08) with a clean on-target centroid (< marginal_centroid_offset_sigma,
            # e.g., wide visual binary hosts like HD 80606) routes to HOLD_NEED_DATA rather than false REJECT.
            v_shaped_val = packet.metrics.get("transit_fit_morphology", {}).get("v_shaped", False)
            is_v_shaped = bool(v_shaped_val) if isinstance(v_shaped_val, bool) else False
            borderline_trap = (
                (fpp_num + 0.02 * jitter >= 0.15)
                or (nfpp_num >= 0.08)
                or (nfpp_num >= 0.02 and cent_num >= marg_cent_thresh)
                or (cent_num + 0.25 * jitter >= 2.3 and blends_num >= 1)
            )
            fpp_hold_val = packet.thresholds.get("fpp_hold_threshold", 0.06)
            fpp_hold_thresh = (
                float(fpp_hold_val) if isinstance(fpp_hold_val, (int, float)) else 0.06
            )
            # Reserve HOLD_NEED_DATA strictly for genuine astrophysical ambiguity (not missing
            # optional external telemetry such as faint-star Gaia RVS or DataLink/SkyBoT timeouts).
            needs_followup_hold = (
                (fpp_hold_thresh <= fpp_num + 0.01 * jitter < 0.15)
                or (nfpp_num >= 0.02)
                or (is_v_shaped and rp_num > float(warn_rp or 1.5))
                or (rp_num > float(warn_rp or 1.5) and cent_num >= marg_cent_thresh)
                or (blends_num >= 1 and cent_num >= marg_cent_thresh)
            )

            if isinstance(fpp_p50, (int, float)) and isinstance(fpp_warn, (int, float)):
                if fpp_num >= float(fpp_warn):
                    key_risks.append(
                        f"Elevated indicative FPP={self._fmt_num(fpp_p50)} vs "
                        f"warn_threshold={self._fmt_num(fpp_warn)} (fail={self._fmt_num(fpp_fail)})."
                    )
            if isinstance(centroid_sig, (int, float)) and isinstance(max_cent, (int, float)):
                if cent_num >= 2.0:
                    key_risks.append(
                        f"Marginal DIA centroid offset={self._fmt_num(centroid_sig)} sigma "
                        f"(limit={self._fmt_num(max_cent)})."
                    )
            if isinstance(rp_rjup, (int, float)) and isinstance(warn_rp, (int, float)):
                if rp_num > float(warn_rp):
                    key_risks.append(
                        f"Cool-giant radius Rp={self._fmt_num(rp_rjup)} R_Jup exceeds "
                        f"warn={self._fmt_num(warn_rp)} (fail={self._fmt_num(max_rp)})."
                    )
            if isinstance(n_blends, (int, float)) and blends_num > 0:
                key_risks.append(
                    f"Capable Gaia blend count={self._fmt_num(n_blends)} "
                    f"(dilution={self._fmt_num(dilution)})."
                )
            if isinstance(m_rv, (int, float)) and float(m_rv) > 13.0:
                key_risks.append(
                    f"Implied Gaia RV companion mass={self._fmt_num(m_rv)} M_Jup "
                    f"(stellar limit={self._fmt_num(m_star)})."
                )
            if isinstance(nfpp_p50, (int, float)) and isinstance(nfpp_warn, (int, float)) and nfpp_num >= float(nfpp_warn):
                key_risks.append(
                    f"Nearby FPP={self._fmt_num(nfpp_p50)} >= warn={self._fmt_num(nfpp_warn)}."
                )

            if borderline_trap:
                disposition = "REJECT"
                summary = (
                    f"REJECT: compound adversarial risk at T0={self._fmt_num(t0_val)} "
                    f"(depth={self._fmt_num(depth_val)} ppm, duration={self._fmt_num(dur_val)} h, "
                    f"SNR={self._fmt_num(snr_val)})."
                )
            elif needs_followup_hold:
                disposition = "HOLD_NEED_DATA"
                summary = (
                    f"HOLD_NEED_DATA: moderate unresolved risk at T0={self._fmt_num(t0_val)} "
                    f"(depth={self._fmt_num(depth_val)} ppm, duration={self._fmt_num(dur_val)} h); "
                    "RV/AO follow-up required."
                )
            else:
                disposition = "CANDIDATE_FOR_HUMAN_REVIEW"
                summary = (
                    f"CANDIDATE_FOR_HUMAN_REVIEW: survived deterministic falsification at "
                    f"T0={self._fmt_num(t0_val)} (duration={self._fmt_num(dur_val)} h, "
                    f"depth={self._fmt_num(depth_val)} ppm, SNR={self._fmt_num(snr_val)}); "
                    "FPP_INDICATIVE requires RV mass for confirmation."
                )

        raw = AgentVerdict(
            candidate_id=packet.candidate_id,
            reviewer_role="skeptic",
            disposition=disposition,
            summary=summary,
            key_risks=key_risks,
            citations=list(citations.values()),
        )
        return validate_and_gate_verdict(packet, raw)


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return cleaned


def _load_png_base64(image_path: str | Path | None) -> str | None:
    """Read a PNG file from disk and return its base64-encoded ASCII string."""
    if not image_path:
        return None
    p = Path(image_path)
    if not p.is_file():
        return None
    return base64.b64encode(p.read_bytes()).decode("ascii")


class HttpLlmSkepticBackend:
    """HTTP REST Skeptic backend supporting OpenAI, Anthropic, and Gemini APIs via `httpx`."""

    is_live_llm: bool = True

    def __init__(
        self,
        provider: Literal["openai", "anthropic", "gemini"],
        api_key: str,
        model_id: str | None = None,
        http_client: httpx.Client | None = None,
        timeout_s: float = 45.0,
        temperature: float = 0.0,
    ) -> None:
        self.provider = provider
        self.api_key = api_key
        default_models = {
            "openai": "gpt-4.1-mini",
            "anthropic": "claude-3-5-sonnet-latest",
            "gemini": "gemini-2.5-flash",
        }
        self.model_id = model_id or default_models[provider]
        self.backend_name = f"http_llm_{provider}"
        self._http = http_client
        self._timeout_s = timeout_s
        self._temperature = temperature

    def evaluate(
        self,
        packet: SkepticPacket,
        rubric_text: str,
        image_path: str | Path | None = None,
    ) -> AgentVerdict:
        resolved_img = image_path if image_path is not None else packet.four_panel_png_path
        img_b64 = _load_png_base64(resolved_img)
        # Never leak local file paths in the JSON prompt sent to the LLM.
        packet_payload = packet.model_dump(mode="json", exclude={"four_panel_png_path"})
        user_msg = (
            "Evaluate this blinded SkepticPacket strictly under the rubric and return ONLY valid JSON "
            "matching AgentVerdict keys (candidate_id, reviewer_role, disposition, summary, key_risks, citations):\n"
            + json.dumps(packet_payload, indent=2, sort_keys=True)
        )
        if img_b64 is not None:
            user_msg += (
                "\n\nA blinded 4-panel diagnostic PNG is attached. Visually inspect Panel 1 "
                "(light curve, ramps, gaps, periodic spot modulation), Panel 2 (difference image "
                "and centroid), Panel 3 (period posterior), and Panel 4 (mass limits) for any "
                "unmodeled artifacts, while grounding all numeric claims in SkepticPacket citations."
            )
        own = self._http is None
        client = self._http or httpx.Client(timeout=self._timeout_s)
        try:
            if self.provider == "openai":
                user_content: Any = (
                    [
                        {"type": "text", "text": user_msg},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                    ]
                    if img_b64 is not None
                    else user_msg
                )
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model_id,
                        "temperature": self._temperature,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": rubric_text},
                            {"role": "user", "content": user_content},
                        ],
                    },
                )
                resp.raise_for_status()
                raw_text = resp.json()["choices"][0]["message"]["content"]
            elif self.provider == "anthropic":
                ant_content: Any = (
                    [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": img_b64,
                            },
                        },
                        {"type": "text", "text": user_msg},
                    ]
                    if img_b64 is not None
                    else user_msg
                )
                resp = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    json={
                        "model": self.model_id,
                        "max_tokens": 1500,
                        "temperature": self._temperature,
                        "system": rubric_text,
                        "messages": [{"role": "user", "content": ant_content}],
                    },
                )
                resp.raise_for_status()
                raw_text = resp.json()["content"][0]["text"]
            else:
                gem_parts: list[dict[str, Any]] = [{"text": user_msg}]
                if img_b64 is not None:
                    gem_parts.append(
                        {"inlineData": {"mimeType": "image/png", "data": img_b64}}
                    )
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model_id}:generateContent?key={self.api_key}"
                )
                resp = client.post(
                    url,
                    json={
                        "systemInstruction": {"parts": [{"text": rubric_text}]},
                        "contents": [{"role": "user", "parts": gem_parts}],
                        "generationConfig": {
                            "temperature": self._temperature,
                            "responseMimeType": "application/json",
                        },
                    },
                )
                resp.raise_for_status()
                raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        finally:
            if own:
                client.close()

        parsed = json.loads(_strip_json_fences(raw_text))
        parsed.setdefault("candidate_id", packet.candidate_id)
        parsed.setdefault("reviewer_role", "skeptic")
        raw_verdict = AgentVerdict.model_validate(parsed)
        return validate_and_gate_verdict(packet, raw_verdict)


def auto_select_skeptic_backend(
    prefer_live_llm: bool = False,
    temperature: float = 0.0,
    seed: int | None = None,
) -> SkepticBackend:
    """Select an HTTP LLM backend if requested & API key is set, else `DeterministicSkepticBackend`."""
    if prefer_live_llm:
        if os.environ.get("OPENAI_API_KEY"):
            return HttpLlmSkepticBackend("openai", os.environ["OPENAI_API_KEY"], temperature=temperature)
        if os.environ.get("ANTHROPIC_API_KEY"):
            return HttpLlmSkepticBackend("anthropic", os.environ["ANTHROPIC_API_KEY"], temperature=temperature)
        if os.environ.get("GEMINI_API_KEY"):
            return HttpLlmSkepticBackend("gemini", os.environ["GEMINI_API_KEY"], temperature=temperature)
    return DeterministicSkepticBackend(temperature=temperature, seed=seed)


def run_skeptic_review(
    packet: SkepticPacket,
    backend: SkepticBackend | None = None,
    store: db.ExoMonoDB | None = None,
    tic_id: int | None = None,
    sector: int = 0,
    run_id: str = "skeptic_audit",
    image_path: str | Path | None = None,
) -> AgentVerdict:
    """Run isolated Adversarial Skeptic audit, enforce validation & FAIL gate, and optionally log to DB."""
    be = backend or DeterministicSkepticBackend()
    rubric = load_skeptic_rubric()
    eval_packet = (
        packet.model_copy(update={"four_panel_png_path": str(image_path)})
        if image_path is not None
        else packet
    )
    verdict = be.evaluate(eval_packet, rubric)
    verdict = validate_and_gate_verdict(eval_packet, verdict)

    if store is not None:
        resolved_tic = tic_id if tic_id is not None else 0
        if store.get_target(resolved_tic) is None:
            store.upsert_target(
                db.TargetRecord(
                    tic_id=resolved_tic,
                    ra_deg=0.0,
                    dec_deg=0.0,
                    sectors_observed=[sector] if sector > 0 else [],
                )
            )
        if (
            store.connection.execute(
                "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            is None
        ):
            store.create_run(
                run_id=run_id,
                mode=packet.discovery_mode,
                config_hash="skeptic_audit",
            )
        if (
            store.connection.execute(
                "SELECT 1 FROM candidates WHERE candidate_id = ?", (packet.candidate_id,)
            ).fetchone()
            is None
        ):
            store.insert_candidate(
                db.CandidateRecord(
                    candidate_id=packet.candidate_id,
                    run_id=run_id,
                    tic_id=resolved_tic,
                    discovery_mode=packet.discovery_mode,
                    t0_btjd=packet.t0_btjd,
                    duration_hours=packet.duration_hours,
                    depth_ppm=packet.depth_ppm,
                    snr=packet.snr_red,
                    sector=sector,
                    status="REJECTED" if verdict.disposition == "REJECT" else "VETTED",
                )
            )
        store.record_agent_review(
            db.AgentReviewRecord(
                candidate_id=packet.candidate_id,
                reviewer_role="skeptic",
                disposition=verdict.disposition,
                payload=verdict.model_dump(mode="json"),
            )
        )

    return verdict
