"""CLI & reusable entrypoint: Pre-register single-transit predictions with SHA-256."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

from absl import app
from absl import flags
from absl import logging

from exomono import config
from exomono.report import preregister as prereg_mod
from exomono.storage import db

_CANDIDATE_ID = flags.DEFINE_string("candidate_id", "", "Candidate ID.")
_TIC_ID = flags.DEFINE_integer("tic_id", None, "Target TIC ID.")
_GAIA_SOURCE_ID = flags.DEFINE_integer("gaia_source_id", None, "Optional Gaia DR4 source_id.")
_T0_BTJD = flags.DEFINE_float("t0_btjd", None, "Observed mid-transit time (BTJD).")
_DURATION_HOURS = flags.DEFINE_float("duration_hours", None, "Transit duration (hours).")
_DEPTH_PPM = flags.DEFINE_float("depth_ppm", None, "Transit depth (ppm).")
_PERIOD_P16 = flags.DEFINE_float("period_p16_days", 100.0, "16th percentile period (days).")
_PERIOD_P50 = flags.DEFINE_float("period_p50_days", 250.0, "50th percentile period (days).")
_PERIOD_P84 = flags.DEFINE_float("period_p84_days", 500.0, "84th percentile period (days).")
_HOST_TEFF_K = flags.DEFINE_float("host_teff_k", 5778.0, "Host Teff (K).")
_SECTOR = flags.DEFINE_integer("sector", 0, "Primary TESS sector.")
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir", "artifacts/preregistrations", "Directory to write manifest and Zenodo/OTS artifacts."
)
_CREATE_GIT_TAG = flags.DEFINE_boolean(
    "create_git_tag", False, "Create signed (or annotated fallback) git tag."
)
_SUBMIT_OTS = flags.DEFINE_boolean(
    "submit_ots", False, "Submit canonical SHA-256 to OpenTimestamps public calendar."
)
_EXPORT_ZENODO = flags.DEFINE_boolean(
    "export_zenodo", True, "Write Zenodo deposition metadata JSON alongside manifest."
)
_ZENODO_TOKEN = flags.DEFINE_string(
    "zenodo_token", "", "Optional Zenodo API bearer token for draft creation."
)


def _current_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:  # pylint: disable=broad-except
        pass
    return "unknown"


def execute_preregistration(
    candidate_id: str,
    tic_id: int,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    period_p16_days: float,
    period_p50_days: float,
    period_p84_days: float,
    output_dir: str | Path,
    cfg: config.PipelineConfig,
    gaia_dr4_source_id: int | None = None,
    host_teff_k: float = 5778.0,
    sector: int = 0,
    create_git_tag: bool = False,
    submit_ots: bool = False,
    export_zenodo: bool = True,
    zenodo_token: str = "",
) -> dict[str, Any]:
    """Build manifest, persist in `ExoMonoDB`, write artifacts, and execute timestamp hooks."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = prereg_mod.build_preregistration_manifest(
        candidate_id=candidate_id,
        tic_id=tic_id,
        gaia_dr4_source_id=gaia_dr4_source_id,
        t0_btjd=t0_btjd,
        duration_hours=duration_hours,
        depth_ppm=depth_ppm,
        period_p16_days=period_p16_days,
        period_p50_days=period_p50_days,
        period_p84_days=period_p84_days,
        git_commit=_current_git_commit(),
        config_hash=cfg.config_hash(),
        host_teff_k=host_teff_k,
    )

    manifest_path = out_dir / f"{candidate_id}_preregistration.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with db.ExoMonoDB(cfg.db_path) as store:
        prereg_mod.persist_preregistration(store, manifest, sector=sector)

    summary: dict[str, Any] = {
        "candidate_id": manifest.candidate_id,
        "tic_id": manifest.tic_id,
        "sha256": manifest.sha256,
        "falsification_criterion": manifest.falsification_criterion,
        "manifest_path": str(manifest_path),
    }

    if export_zenodo:
        meta_path, upload_info = prereg_mod.export_zenodo_deposition(
            manifest,
            out_dir,
            zenodo_token=zenodo_token,
        )
        summary["zenodo_metadata_path"] = str(meta_path)
        summary["zenodo_upload"] = upload_info

    if create_git_tag:
        tag_name = f"prereg-{manifest.candidate_id}-{manifest.sha256[:10]}"
        mode, created = prereg_mod.create_signed_git_tag(
            tag_name=tag_name,
            message=f"ExoMono pre-registration sha256={manifest.sha256}",
        )
        summary["git_tag"] = {"tag_name": tag_name, "mode": mode, "created": created}

    if submit_ots:
        try:
            ots_bytes = prereg_mod.submit_opentimestamps(manifest.sha256)
            ots_path = out_dir / f"{candidate_id}_preregistration.ots"
            ots_path.write_bytes(ots_bytes)
            summary["ots_path"] = str(ots_path)
        except Exception as exc:  # pylint: disable=broad-except
            logging.warning("OpenTimestamps submission failed: %s", exc)
            summary["ots_error"] = str(exc)

    return summary


def main(argv: list[str]) -> None:
    del argv
    if _TIC_ID.value is None or _T0_BTJD.value is None or _DURATION_HOURS.value is None or _DEPTH_PPM.value is None:
        raise app.UsageError(
            "--tic_id, --t0_btjd, --duration_hours, and --depth_ppm are required."
        )
    cfg = config.load_config_from_flags()
    cand_id = _CANDIDATE_ID.value or f"tic{_TIC_ID.value}_s{_SECTOR.value}_t{_T0_BTJD.value:.2f}"

    summary = execute_preregistration(
        candidate_id=cand_id,
        tic_id=int(_TIC_ID.value),
        t0_btjd=float(_T0_BTJD.value),
        duration_hours=float(_DURATION_HOURS.value),
        depth_ppm=float(_DEPTH_PPM.value),
        period_p16_days=float(_PERIOD_P16.value),
        period_p50_days=float(_PERIOD_P50.value),
        period_p84_days=float(_PERIOD_P84.value),
        output_dir=_OUTPUT_DIR.value,
        cfg=cfg,
        gaia_dr4_source_id=_GAIA_SOURCE_ID.value,
        host_teff_k=float(_HOST_TEFF_K.value),
        sector=int(_SECTOR.value),
        create_git_tag=_CREATE_GIT_TAG.value,
        submit_ots=_SUBMIT_OTS.value,
        export_zenodo=_EXPORT_ZENODO.value,
        zenodo_token=_ZENODO_TOKEN.value,
    )

    if cfg.output_format == "json":
        print(json.dumps(summary, indent=2))
    else:
        print(f"# Pre-Registration Recorded: {summary['candidate_id']} (TIC {summary['tic_id']})")
        print(f"- **SHA-256:** `{summary['sha256']}`")
        print(f"- **Falsification Criterion:** {summary['falsification_criterion']}")
        print(f"- **Manifest:** `{summary['manifest_path']}`")


if __name__ == "__main__":
    app.run(main)
