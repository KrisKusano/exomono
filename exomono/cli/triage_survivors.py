"""CLI utility to merge blinded campaign survivor packets and ingest Antigravity LLM verdicts."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Sequence

from absl import app
from absl import flags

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
    "Directory to write blinded_survivors.json and llm_triage_report.{json,md}.",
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


def merge_survivor_packets(
    input_root: Path,
    output_path: Path,
    extra_packet_files: Sequence[Path] = (),
) -> list[dict[str, Any]]:
    """Collect and deduplicate all non-FAIL blinded SkepticPackets across campaign stages."""
    files = list(sorted(Path(input_root).rglob("*_survivor_packets.json")))
    files.extend(Path(p) for p in extra_packet_files)

    merged: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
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
            if pkt.candidate_id in seen_ids:
                continue
            seen_ids.add(pkt.candidate_id)
            merged.append(pkt.model_dump(mode="json"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def ingest_llm_verdicts(
    packets_path: Path,
    verdicts_path: Path,
    output_dir: Path,
    db_path: Path | None = None,
    llm_model_label: str = "Antigravity (Gemini 4 Neon Medium)",
) -> dict[str, Any]:
    """Validate LLM verdicts through `validate_and_gate_verdict` and write triage report."""
    raw_pkts = json.loads(Path(packets_path).read_text(encoding="utf-8"))
    raw_verdicts = json.loads(Path(verdicts_path).read_text(encoding="utf-8"))

    pkt_by_id = {
        p["candidate_id"]: SkepticPacket.model_validate(p) for p in raw_pkts
    }
    gated_records: list[dict[str, Any]] = []

    store = db.ExoMonoDB(db_path) if db_path is not None else None
    try:
        for item in raw_verdicts:
            cid = str(item.get("candidate_id", ""))
            if cid not in pkt_by_id:
                continue
            pkt = pkt_by_id[cid]
            gated = validate_and_gate_verdict(pkt, AgentVerdict.model_validate(item))
            if store is not None:
                if (
                    store.connection.execute(
                        "SELECT 1 FROM candidates WHERE candidate_id = ?", (cid,)
                    ).fetchone()
                    is not None
                ):
                    store.record_agent_review(
                        db.AgentReviewRecord(
                            candidate_id=cid,
                            reviewer_role="skeptic_llm",
                            disposition=gated.disposition,
                            payload=gated.model_dump(mode="json"),
                        )
                    )
            gated_records.append(
                {
                    "candidate_id": cid,
                    "discovery_mode": pkt.discovery_mode,
                    "t0_btjd": pkt.t0_btjd,
                    "duration_hours": pkt.duration_hours,
                    "depth_ppm": pkt.depth_ppm,
                    "snr_red": pkt.snr_red,
                    "aggregate_deterministic_status": pkt.aggregate_deterministic_status,
                    "disposition": gated.disposition,
                    "citation_validation_passed": bool(gated.citation_validation_passed),
                    "deterministic_fail_locked": bool(gated.deterministic_fail_locked),
                    "validation_errors": list(gated.validation_errors),
                    "summary": gated.summary,
                    "key_risks": list(gated.key_risks),
                }
            )
    finally:
        if store is not None:
            store.close()

    # Rank CANDIDATE_FOR_HUMAN_REVIEW first, then HOLD_NEED_DATA, then REJECT (by SNR desc)
    rank_order = {"CANDIDATE_FOR_HUMAN_REVIEW": 0, "HOLD_NEED_DATA": 1, "REJECT": 2}
    gated_records.sort(key=lambda r: (rank_order.get(r["disposition"], 9), -float(r["snr_red"])))

    n_cand = sum(1 for r in gated_records if r["disposition"] == "CANDIDATE_FOR_HUMAN_REVIEW")
    n_hold = sum(1 for r in gated_records if r["disposition"] == "HOLD_NEED_DATA")
    n_rej = sum(1 for r in gated_records if r["disposition"] == "REJECT")
    n_cit_ok = sum(1 for r in gated_records if r["citation_validation_passed"])

    report = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "llm_model": llm_model_label,
        "n_survivors_audited": len(gated_records),
        "n_candidates_for_human_review": n_cand,
        "n_hold_need_data": n_hold,
        "n_rejected": n_rej,
        "citation_validation_pass_count": n_cit_ok,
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
        f"- **Non-`FAIL` Survivors Audited:** {len(gated_records)}",
        f"- **`CANDIDATE_FOR_HUMAN_REVIEW`:** **{n_cand}**",
        f"- **`HOLD_NEED_DATA`:** {n_hold}",
        f"- **`REJECT`:** {n_rej}",
        f"- **Citation Validation Pass Rate:** {n_cit_ok}/{len(gated_records)}",
        "",
        "| Candidate ID | Mode | T0 (BTJD) | Dur (h) | Depth (ppm) | SNR | Det. Status | LLM Disposition | Cit Valid | Summary |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :---: | :--- |",
    ]
    for r in gated_records:
        summary_clean = str(r["summary"]).replace("|", "/").replace("\n", " ")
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
        print(f"Merged {len(merged)} blinded non-FAIL survivor packets -> {blinded_path}")
    else:
        if not _VERDICTS_FILE.value:
            raise ValueError("--verdicts_file is required when --mode=ingest.")
        db_p = Path(_DB_PATH.value) if _DB_PATH.value else None
        rep = ingest_llm_verdicts(
            packets_path=blinded_path,
            verdicts_path=Path(_VERDICTS_FILE.value),
            output_dir=out_dir,
            db_path=db_p,
        )
        print(
            f"Ingested {rep['n_survivors_audited']} verdicts: "
            f"CANDIDATE={rep['n_candidates_for_human_review']}, "
            f"HOLD={rep['n_hold_need_data']}, REJECT={rep['n_rejected']}"
        )


if __name__ == "__main__":
    app.run(main)
