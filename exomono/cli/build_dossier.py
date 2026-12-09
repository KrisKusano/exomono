"""CLI & reusable helper: Build 4-panel PNG, HTML/MD dossier, and ExoFOP/RNAAS exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from absl import app
from absl import flags

from exomono import config
from exomono.report import dossier as dossier_mod
from exomono.report import templates
from exomono.storage import db
from exomono.vet.schema import CheckResult, aggregate_status

_CANDIDATE_ID = flags.DEFINE_string("candidate_id", "", "Candidate ID to render.")
_TIC_ID = flags.DEFINE_integer("tic_id", 0, "Target TIC ID.")
_T0_BTJD = flags.DEFINE_float("t0_btjd", 0.0, "Mid-transit time (BTJD).")
_DURATION_HOURS = flags.DEFINE_float("duration_hours", 10.0, "Transit duration (hours).")
_DEPTH_PPM = flags.DEFINE_float("depth_ppm", 3000.0, "Transit depth (ppm).")
_SECTOR = flags.DEFINE_integer("sector", 0, "Primary TESS sector.")
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir", "artifacts/dossiers", "Directory to write rendered dossier files."
)
_DOSSIER_JSON = flags.DEFINE_string(
    "dossier_json",
    "",
    "Optional JSON file matching DossierData or vet_candidate JSON output.",
)
_UPDATE_INDEX = flags.DEFINE_boolean(
    "update_index", True, "Write/update batch triage index.html in output_dir."
)


def load_dossier_data_from_db(store: db.ExoMonoDB, candidate_id: str) -> dossier_mod.DossierData | None:
    """Reconstruct `DossierData` from persisted `ExoMonoDB` rows if present."""
    cand_row = store.connection.execute(
        "SELECT * FROM candidates WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    if cand_row is None:
        return None
    target = store.get_target(int(cand_row["tic_id"]))
    vet_rows = store.get_vetting_results(candidate_id)
    checks = [
        CheckResult(
            name=r.check_name,
            status=r.status,  # type: ignore[arg-type]
            score=float(r.score) if r.score is not None else 0.5,
            metrics=r.metrics,
            explanation=r.explanation,
        )
        for r in vet_rows
    ]
    p16 = p50 = p84 = None
    for chk in checks:
        if chk.name == "period_posterior_window":
            v16 = chk.metrics.get("period_p16_days")
            v50 = chk.metrics.get("period_p50_days")
            v84 = chk.metrics.get("period_p84_days")
            p16 = float(v16) if isinstance(v16, (int, float)) else None
            p50 = float(v50) if isinstance(v50, (int, float)) else None
            p84 = float(v84) if isinstance(v84, (int, float)) else None

    return dossier_mod.DossierData(
        candidate_id=candidate_id,
        tic_id=int(cand_row["tic_id"]),
        gaia_dr4_source_id=target.gaia_dr4_source_id if target else None,
        sector=int(cand_row["sector"]),
        discovery_mode=str(cand_row["discovery_mode"]),
        ra_deg=float(target.ra_deg) if target else 0.0,
        dec_deg=float(target.dec_deg) if target else 0.0,
        tmag=target.tmag if target else None,
        t0_btjd=float(cand_row["t0_btjd"]),
        duration_hours=float(cand_row["duration_hours"]),
        depth_ppm=float(cand_row["depth_ppm"]),
        snr_red=float(cand_row["snr"]),
        host_teff_k=float(target.teff_k) if (target and target.teff_k) else 5778.0,
        host_radius_rsun=float(target.radius_rsun) if (target and target.radius_rsun) else 1.0,
        host_mass_msun=float(target.mass_msun) if (target and target.mass_msun) else 1.0,
        checks=checks,
        aggregate_status=aggregate_status(checks) if checks else "PASS",
        period_p16_days=p16,
        period_p50_days=p50,
        period_p84_days=p84,
        predicted_followup_windows=(
            [(float(cand_row["t0_btjd"]) + p16, float(cand_row["t0_btjd"]) + p84)]
            if (p16 is not None and p84 is not None)
            else []
        ),
    )


def build_dossier_bundle(
    dossier: dossier_mod.DossierData,
    output_dir: str | Path,
    update_index: bool = True,
) -> dict[str, Any]:
    """Render 4-panel PNG, HTML/MD dossier, ExoFOP & RNAAS exports, and triage index."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    png_name = f"{dossier.candidate_id}_4panel.png"
    png_path = dossier_mod.render_four_panel_png(
        output_path=out_dir / png_name,
        candidate_id=dossier.candidate_id,
        t0_btjd=dossier.t0_btjd,
        duration_hours=dossier.duration_hours,
        depth_ppm=dossier.depth_ppm,
        mass_limit_curve=dossier_mod.compute_companion_mass_limit_curve(
            host_mass_msun=dossier.host_mass_msun,
            parallax_mas=dossier.parallax_mas,
            archival_summary=dossier.archival_summary,
        ),
    )

    chrom = dossier.chromaticity or dossier_mod.compute_chromaticity_predictions(
        depth_ppm=dossier.depth_ppm,
        host_teff_k=dossier.host_teff_k,
    )
    enriched = dossier.model_copy(
        update={"four_panel_png_path": png_name, "chromaticity": chrom}
    )
    rendered = dossier_mod.build_candidate_dossier(enriched, out_dir, png_filename=png_name)

    exofop_path = out_dir / f"{enriched.candidate_id}_exofop.txt"
    exofop_path.write_text(templates.render_exofop_submission(enriched), encoding="utf-8")

    rnaas_path = out_dir / f"{enriched.candidate_id}_rnaas.tex"
    rnaas_path.write_text(templates.render_rnaas_note(enriched), encoding="utf-8")

    index_path: Path | None = None
    if update_index:
        index_path = dossier_mod.build_triage_index_html(
            [(enriched, Path(rendered.html_path).name)],
            out_dir / "index.html",
        )

    return {
        "candidate_id": enriched.candidate_id,
        "aggregate_status": enriched.aggregate_status,
        "png_path": str(png_path),
        "html_path": rendered.html_path,
        "markdown_path": rendered.markdown_path,
        "exofop_path": str(exofop_path),
        "rnaas_path": str(rnaas_path),
        "index_path": str(index_path) if index_path else None,
    }


def _dossier_from_json_file(json_path: Path) -> dossier_mod.DossierData:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if "checks" in raw and isinstance(raw["checks"], list) and "t0_btjd" in raw:
        return dossier_mod.DossierData.model_validate(raw)
    # Accept vet_candidate CLI JSON schema cleanly
    checks = [CheckResult.model_validate(c) for c in raw.get("checks", [])]
    t0 = 0.0
    dur = 10.0
    depth = 3000.0
    for c in checks:
        if c.name == "transit_fit_morphology":
            t0 = float(c.metrics.get("t0_btjd") or t0)
            dur = float(c.metrics.get("duration_hours") or dur)
            depth = float(c.metrics.get("depth_ppm") or depth)
    return dossier_mod.DossierData(
        candidate_id=str(raw.get("candidate_id") or f"tic{raw.get('tic_id', 0)}"),
        tic_id=int(raw.get("tic_id", 0)),
        sector=int(raw.get("sector", 0)),
        t0_btjd=t0,
        duration_hours=dur,
        depth_ppm=depth,
        checks=checks,
        aggregate_status=raw.get("aggregate_status") or aggregate_status(checks),
        period_p16_days=raw.get("period_p16_days"),
        period_p50_days=raw.get("period_p50_days"),
        period_p84_days=raw.get("period_p84_days"),
        duotransit_aliases_days=raw.get("duotransit_aliases_days", []),
        predicted_followup_windows=raw.get("predicted_followup_windows", []),
    )


def main(argv: list[str]) -> None:
    del argv
    cfg = config.load_config_from_flags()
    dossier_obj: dossier_mod.DossierData | None = None

    if _DOSSIER_JSON.value:
        dossier_obj = _dossier_from_json_file(Path(_DOSSIER_JSON.value))
    elif _CANDIDATE_ID.value and cfg.db_path.exists():
        with db.ExoMonoDB(cfg.db_path) as store:
            dossier_obj = load_dossier_data_from_db(store, _CANDIDATE_ID.value)

    if dossier_obj is None:
        if _TIC_ID.value <= 0:
            raise app.UsageError(
                "Provide --dossier_json, an existing --candidate_id in db_path, or --tic_id > 0."
            )
        cand_id = _CANDIDATE_ID.value or f"tic{_TIC_ID.value}_s{_SECTOR.value}_t{_T0_BTJD.value:.2f}"
        dossier_obj = dossier_mod.DossierData(
            candidate_id=cand_id,
            tic_id=int(_TIC_ID.value),
            sector=int(_SECTOR.value),
            t0_btjd=float(_T0_BTJD.value),
            duration_hours=float(_DURATION_HOURS.value),
            depth_ppm=float(_DEPTH_PPM.value),
            config_hash=cfg.config_hash(),
        )

    summary = build_dossier_bundle(
        dossier=dossier_obj,
        output_dir=_OUTPUT_DIR.value,
        update_index=_UPDATE_INDEX.value,
    )

    if cfg.output_format == "json":
        print(json.dumps(summary, indent=2))
    else:
        print(f"# Dossier Built: {summary['candidate_id']} (**{summary['aggregate_status']}**)")
        print(f"- HTML: `{summary['html_path']}`")
        print(f"- Markdown: `{summary['markdown_path']}`")
        print(f"- 4-Panel PNG: `{summary['png_path']}`")
        print(f"- ExoFOP: `{summary['exofop_path']}` | RNAAS: `{summary['rnaas_path']}`")


if __name__ == "__main__":
    app.run(main)
