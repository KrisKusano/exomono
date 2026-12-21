"""CLI utility to merge blinded campaign survivor packets and ingest Antigravity LLM verdicts."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import re
from typing import Any, Sequence

from absl import app
from absl import flags
from absl import logging

from exomono.agent.protocol import AgentVerdict, SkepticPacket, validate_and_gate_verdict
from exomono.storage import db

_MODE = flags.DEFINE_enum(
    "mode",
    "merge",
    ["merge", "ingest"],
    "Action: 'merge' blinded survivor packets, or 'ingest' Antigravity LLM verdicts.",
)
_INPUT_DIR = flags.DEFINE_string(
    "input_dir",
    "artifacts/campaigns/production",
    "Campaign output root directory containing pilot_*/pilot_*_survivor_packets.json.",
)
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir",
    "artifacts/campaigns/production/triage",
    "Directory to write blinded_survivors.json, blinding_map.json, and llm_triage_report.{json,md}.",
)
_VERDICTS_FILE = flags.DEFINE_string(
    "verdicts_file",
    "",
    "Path to Antigravity LLM raw verdicts JSON (required when --mode=ingest).",
)
_DB_PATH = flags.DEFINE_string(
    "db_path",
    "",
    "Optional ExoMonoDB SQLite path to persist validated LLM agent reviews.",
)
_LLM_MODEL = flags.DEFINE_string(
    "llm_model",
    "Antigravity (Gemini 4 Neon Medium)",
    "Model provenance label recorded in llm_triage_report.{json,md}.",
)

_ID_SCRUB_RE = re.compile(
    r"\b(?:TIC\s*\d+|TOI[-\s]*\d+(?:\.\d+)?|HD\s*\d+|HIP\s*\d+|Gaia\s+DR\d+\s+\d+)\b",
    re.IGNORECASE,
)


def _blind_packet_for_llm(pkt: SkepticPacket, blind_candidate_id: str) -> dict[str, Any]:
    """Return a strictly blinded copy of `SkepticPacket` with opaque ID and scrubbed explanations."""
    scrubbed_checks = []
    for chk in pkt.check_results:
        if chk.name == "novelty_crossmatch":
            nov_stat = chk.metrics.get("novelty_status", "UNKNOWN")
            new_expl = f"Novelty status={nov_stat} (host/planet identifiers scrubbed for blinded audit)."
            new_metrics = {
                k: v for k, v in chk.metrics.items() if k in ("novelty_status", "n_matches")
            }
            scrubbed_checks.append(
                chk.model_copy(update={"explanation": new_expl, "metrics": new_metrics})
            )
        else:
            new_expl = _ID_SCRUB_RE.sub("[REDACTED_ID]", chk.explanation)
            scrubbed_checks.append(chk.model_copy(update={"explanation": new_expl}))

    blinded = pkt.model_copy(
        update={
            "candidate_id": blind_candidate_id,
            "check_results": scrubbed_checks,
            # Scrub local PNG path (which may embed TIC IDs) from blinded JSON export.
            "four_panel_png_path": None,
        }
    )
    return blinded.model_dump(mode="json")


def merge_survivor_packets(
    input_root: Path,
    output_path: Path,
    extra_packet_files: Sequence[Path] = (),
    blinding_map_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Collect, deduplicate, and strictly blind all non-FAIL SkepticPackets across campaign stages.

    Replaces plaintext `candidate_id` (which embeds TIC IDs) with opaque `BLIND-CAND-XXXX` IDs
    and writes the reverse mapping to `blinding_map.json` (unshared with the LLM Skeptic).
    """
    files = list(sorted(Path(input_root).rglob("*_survivor_packets.json")))
    files.extend(Path(p) for p in extra_packet_files)

    merged: list[dict[str, Any]] = []
    blinding_map: dict[str, str] = {}
    seen_real_ids: set[str] = set()
    seq = 0
    for fp in files:
        if not fp.exists():
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            continue
        for item in raw:
            if not isinstance(item, dict):
                continue
            pkt = SkepticPacket.model_validate(item)
            if pkt.aggregate_deterministic_status == "FAIL":
                continue
            if pkt.candidate_id in seen_real_ids:
                continue
            seen_real_ids.add(pkt.candidate_id)
            seq += 1
            blind_id = f"BLIND-CAND-{seq:04d}"
            blinding_map[blind_id] = pkt.candidate_id
            merged.append(_blind_packet_for_llm(pkt, blind_id))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    map_path = blinding_map_path or (output_path.parent / "blinding_map.json")
    map_path.write_text(json.dumps(blinding_map, indent=2), encoding="utf-8")
    return merged


def ingest_llm_verdicts(
    packets_path: Path,
    verdicts_path: Path,
    output_dir: Path,
    db_path: Path | None = None,
    llm_model_label: str = "Antigravity (Gemini 4 Neon Medium)",
    blinding_map_path: Path | None = None,
) -> dict[str, Any]:
    """Validate LLM verdicts through `validate_and_gate_verdict`, quarantine unvalidated ones, and report."""
    raw_pkts = json.loads(Path(packets_path).read_text(encoding="utf-8"))
    raw_verdicts = json.loads(Path(verdicts_path).read_text(encoding="utf-8"))

    map_path = blinding_map_path or (Path(packets_path).parent / "blinding_map.json")
    blinding_map: dict[str, str] = {}
    if map_path.exists():
        try:
            loaded = json.loads(map_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                blinding_map = {str(k): str(v) for k, v in loaded.items()}
        except Exception as exc:  # pylint: disable=broad-except
            logging.warning("Failed to read blinding_map %s: %s", map_path, exc)

    pkt_by_id = {
        p["candidate_id"]: SkepticPacket.model_validate(p) for p in raw_pkts
    }
    gated_records: list[dict[str, Any]] = []
    seen_verdict_ids: set[str] = set()
    n_duplicate_verdicts = 0
    n_unmatched_verdicts = 0
    n_db_persisted = 0
    n_db_skipped_missing_fk = 0

    store = db.ExoMonoDB(db_path) if db_path is not None else None
    try:
        for item in raw_verdicts:
            blind_cid = str(item.get("candidate_id", ""))
            if blind_cid not in pkt_by_id:
                n_unmatched_verdicts += 1
                continue
            if blind_cid in seen_verdict_ids:
                n_duplicate_verdicts += 1
                continue
            seen_verdict_ids.add(blind_cid)

            pkt = pkt_by_id[blind_cid]
            gated = validate_and_gate_verdict(pkt, AgentVerdict.model_validate(item))
            real_cid = blinding_map.get(blind_cid, blind_cid)

            # Quarantine verdicts that failed numeric citation validation so hallucinated
            # candidates are never promoted to CANDIDATE_FOR_HUMAN_REVIEW.
            citation_quarantined = False
            effective_disposition = gated.disposition
            if not gated.citation_validation_passed and effective_disposition == "CANDIDATE_FOR_HUMAN_REVIEW":
                effective_disposition = "HOLD_NEED_DATA"
                citation_quarantined = True

            if store is not None:
                cand_exists = (
                    store.connection.execute(
                        "SELECT 1 FROM candidates WHERE candidate_id = ?", (real_cid,)
                    ).fetchone()
                    is not None
                )
                if cand_exists:
                    # Idempotent upsert-like behavior: avoid duplicate skeptic_llm rows on re-ingest
                    store.connection.execute(
                        "DELETE FROM agent_reviews WHERE candidate_id = ? AND reviewer_role = ?",
                        (real_cid, "skeptic_llm"),
                    )
                    store.record_agent_review(
                        db.AgentReviewRecord(
                            candidate_id=real_cid,
                            reviewer_role="skeptic_llm",
                            disposition=effective_disposition,
                            payload=gated.model_dump(mode="json"),
                        )
                    )
                    n_db_persisted += 1
                else:
                    n_db_skipped_missing_fk += 1
                    logging.warning(
                        "Skipping DB persistence for %s: candidate_id absent from candidates table.",
                        real_cid,
                    )

            gated_records.append(
                {
                    "candidate_id": real_cid,
                    "blind_candidate_id": blind_cid,
                    "discovery_mode": pkt.discovery_mode,
                    "t0_btjd": pkt.t0_btjd,
                    "duration_hours": pkt.duration_hours,
                    "depth_ppm": pkt.depth_ppm,
                    "snr_red": pkt.snr_red,
                    "aggregate_deterministic_status": pkt.aggregate_deterministic_status,
                    "disposition": effective_disposition,
                    "raw_disposition": gated.disposition,
                    "citation_validation_passed": bool(gated.citation_validation_passed),
                    "citation_quarantined": citation_quarantined,
                    "deterministic_fail_locked": bool(gated.deterministic_fail_locked),
                    "validation_errors": list(gated.validation_errors),
                    "summary": gated.summary,
                    "key_risks": list(gated.key_risks),
                }
            )
    finally:
        if store is not None:
            store.close()

    n_missing_packets = len(pkt_by_id) - len(seen_verdict_ids)

    # Rank validated CANDIDATE_FOR_HUMAN_REVIEW first, then HOLD_NEED_DATA, then REJECT (by SNR desc)
    rank_order = {"CANDIDATE_FOR_HUMAN_REVIEW": 0, "HOLD_NEED_DATA": 1, "REJECT": 2}
    gated_records.sort(
        key=lambda r: (
            rank_order.get(r["disposition"], 9),
            1 if r["citation_quarantined"] else 0,
            -float(r["snr_red"]),
        )
    )

    n_cand = sum(1 for r in gated_records if r["disposition"] == "CANDIDATE_FOR_HUMAN_REVIEW")
    n_hold = sum(1 for r in gated_records if r["disposition"] == "HOLD_NEED_DATA")
    n_rej = sum(1 for r in gated_records if r["disposition"] == "REJECT")
    n_cit_ok = sum(1 for r in gated_records if r["citation_validation_passed"])
    n_quar = sum(1 for r in gated_records if r["citation_quarantined"])

    report = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "llm_model": llm_model_label,
        "n_survivors_audited": len(gated_records),
        "n_candidates_for_human_review": n_cand,
        "n_hold_need_data": n_hold,
        "n_rejected": n_rej,
        "n_citation_quarantined": n_quar,
        "citation_validation_pass_count": n_cit_ok,
        "n_unmatched_verdicts": n_unmatched_verdicts,
        "n_duplicate_verdicts": n_duplicate_verdicts,
        "n_missing_packets": n_missing_packets,
        "n_db_persisted": n_db_persisted,
        "n_db_skipped_missing_fk": n_db_skipped_missing_fk,
        "records": gated_records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "llm_triage_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# ExoMono Production Campaign — Antigravity LLM Skeptic Triage Report",
        "",
        f"- **Model:** `{llm_model_label}`",
        f"- **Non-`FAIL` Survivors Audited:** {len(gated_records)} (missing verdicts: {n_missing_packets}, unmatched: {n_unmatched_verdicts}, duplicates ignored: {n_duplicate_verdicts})",
        f"- **`CANDIDATE_FOR_HUMAN_REVIEW`:** **{n_cand}**",
        f"- **`HOLD_NEED_DATA`:** {n_hold} (citation-quarantined: {n_quar})",
        f"- **`REJECT`:** {n_rej}",
        f"- **Citation Validation Pass Rate:** {n_cit_ok}/{len(gated_records)}",
        "",
        "| Candidate ID | Mode | T0 (BTJD) | Dur (h) | Depth (ppm) | SNR | Det. Status | LLM Disposition | Cit Valid | Summary / Errors |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :---: | :--- |",
    ]
    for r in gated_records:
        summary_clean = (
            str(r["summary"]).replace("|", "/").replace("\r", " ").replace("\n", " ")
        )
        if r["validation_errors"]:
            errs_clean = "; ".join(r["validation_errors"]).replace("|", "/").replace("\r", " ").replace("\n", " ")
            summary_clean = f"{summary_clean} [VALIDATION_ERRORS: {errs_clean}]"
        md_lines.append(
            f"| `{r['candidate_id']}` | `{r['discovery_mode']}` | {r['t0_btjd']:.2f} | "
            f"{r['duration_hours']:.1f} | {r['depth_ppm']:.0f} | {r['snr_red']:.1f} | "
            f"`{r['aggregate_deterministic_status']}` | **`{r['disposition']}`** | "
            f"{r['citation_validation_passed']} | {summary_clean} |"
        )
    (output_dir / "llm_triage_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main(argv: list[str]) -> None:
    del argv
    out_dir = Path(_OUTPUT_DIR.value)
    blinded_path = out_dir / "blinded_survivors.json"
    if _MODE.value == "merge":
        merged = merge_survivor_packets(Path(_INPUT_DIR.value), blinded_path)
        print(f"Merged {len(merged)} strictly blinded non-FAIL survivor packets -> {blinded_path}")
    else:
        if not _VERDICTS_FILE.value:
            raise ValueError("--verdicts_file is required when --mode=ingest.")
        db_p = Path(_DB_PATH.value) if _DB_PATH.value else None
        rep = ingest_llm_verdicts(
            packets_path=blinded_path,
            verdicts_path=Path(_VERDICTS_FILE.value),
            output_dir=out_dir,
            db_path=db_p,
            llm_model_label=str(_LLM_MODEL.value),
        )
        print(
            f"Ingested {rep['n_survivors_audited']} verdicts: "
            f"CANDIDATE={rep['n_candidates_for_human_review']}, "
            f"HOLD={rep['n_hold_need_data']} (quarantined={rep['n_citation_quarantined']}), "
            f"REJECT={rep['n_rejected']}"
        )


if __name__ == "__main__":
    app.run(main)
