"""Tamper-evident candidate pre-registration, canonical SHA-256, and timestamp hooks."""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Callable, Sequence

import httpx
from pydantic import BaseModel, Field

from exomono.report.dossier import ChromaticityPrediction, compute_chromaticity_predictions
from exomono.storage import db


class PreregistrationManifest(BaseModel):
    """Cryptographically hashed prediction & quantitative falsification record."""

    schema_version: str = "1.0"
    candidate_id: str
    tic_id: int
    gaia_dr4_source_id: int | None = None
    created_utc: str
    git_commit: str
    config_hash: str
    t0_btjd: float
    duration_hours: float
    depth_ppm: float
    period_p16_days: float
    period_p50_days: float
    period_p84_days: float
    predicted_followup_windows: list[list[float]] = Field(default_factory=list)
    chromaticity_predictions: dict[str, dict[str, float]] = Field(default_factory=dict)
    falsification_criterion: str
    sha256: str = ""


def canonical_manifest_json(manifest: PreregistrationManifest) -> str:
    """Serialize manifest deterministically with sorted keys, excluding `sha256`."""
    data = manifest.model_dump(mode="json", exclude={"sha256"})
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_manifest_sha256(manifest: PreregistrationManifest) -> str:
    """Compute canonical SHA-256 hex digest over sorted JSON excluding `sha256`."""
    payload = canonical_manifest_json(manifest).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_manifest_sha256(manifest: PreregistrationManifest) -> bool:
    """Verify that `manifest.sha256` matches the canonical SHA-256 of its fields."""
    if not manifest.sha256:
        return False
    return manifest.sha256 == compute_manifest_sha256(manifest)


def default_falsification_criterion(
    depth_ppm: float,
    predicted_followup_windows: Sequence[Sequence[float]],
    min_depth_fraction: float = 0.5,
    sigma_threshold: float = 5.0,
) -> str:
    """Construct an explicit quantitative rejection criterion for follow-up."""
    min_depth = max(1.0, float(depth_ppm) * float(min_depth_fraction))
    if predicted_followup_windows:
        win_start = float(predicted_followup_windows[0][0])
        win_end = float(predicted_followup_windows[0][1])
        win_str = f"[{win_start:.4f}, {win_end:.4f}] BTJD"
    else:
        win_str = "the predicted ephemeris window"
    return (
        f"No transit deeper than {min_depth:.0f} ppm inside {win_str} "
        f"at >= {sigma_threshold:.1f} sigma => candidate rejected"
    )


def build_preregistration_manifest(
    candidate_id: str,
    tic_id: int,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    period_p16_days: float,
    period_p50_days: float,
    period_p84_days: float,
    gaia_dr4_source_id: int | None = None,
    git_commit: str = "HEAD",
    config_hash: str = "unknown",
    created_utc: str | None = None,
    predicted_followup_windows: Sequence[Sequence[float]] | None = None,
    chromaticity: Sequence[ChromaticityPrediction] | None = None,
    host_teff_k: float = 5778.0,
    falsification_criterion: str | None = None,
) -> PreregistrationManifest:
    """Build a complete `PreregistrationManifest` and populate its canonical SHA-256."""
    if predicted_followup_windows is not None:
        windows = [[float(w[0]), float(w[1])] for w in predicted_followup_windows]
    else:
        # Next transit window T0 + [P16, P84]
        windows = [[float(t0_btjd + period_p16_days), float(t0_btjd + period_p84_days)]]

    chrom_list = list(
        chromaticity
        if chromaticity is not None
        else compute_chromaticity_predictions(depth_ppm=depth_ppm, host_teff_k=host_teff_k)
    )
    chrom_map: dict[str, dict[str, float]] = {
        c.band_name: {
            "effective_wavelength_nm": float(c.effective_wavelength_nm),
            "planet_depth_ppm": float(c.planet_depth_ppm),
            "eb_depth_ppm": float(c.eb_depth_ppm),
            "delta_depth_over_depth": float(c.delta_depth_over_depth),
        }
        for c in chrom_list
    }

    crit = falsification_criterion or default_falsification_criterion(
        depth_ppm=depth_ppm,
        predicted_followup_windows=windows,
    )

    draft = PreregistrationManifest(
        candidate_id=candidate_id,
        tic_id=tic_id,
        gaia_dr4_source_id=gaia_dr4_source_id,
        created_utc=created_utc or datetime.datetime.now(datetime.timezone.utc).isoformat(),
        git_commit=git_commit,
        config_hash=config_hash,
        t0_btjd=float(t0_btjd),
        duration_hours=float(duration_hours),
        depth_ppm=float(depth_ppm),
        period_p16_days=float(period_p16_days),
        period_p50_days=float(period_p50_days),
        period_p84_days=float(period_p84_days),
        predicted_followup_windows=windows,
        chromaticity_predictions=chrom_map,
        falsification_criterion=crit,
        sha256="",
    )
    digest = compute_manifest_sha256(draft)
    return draft.model_copy(update={"sha256": digest})


def create_signed_git_tag(
    tag_name: str,
    message: str,
    repo_dir: Path | str | None = None,
    allow_annotated_fallback: bool = True,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> tuple[str, bool]:
    """Create a GPG-signed git tag (`git tag -s`), with annotated fallback (`git tag -a`).

    Returns `(mode, created)` where `mode` is `"signed"`, `"annotated"`, or `"failed"`.
    """
    exec_fn = runner or subprocess.run
    cwd = str(repo_dir) if repo_dir is not None else None

    res_signed = exec_fn(
        ["git", "tag", "-s", tag_name, "-m", message],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if res_signed.returncode == 0:
        return "signed", True

    if not allow_annotated_fallback:
        return "failed", False

    res_ann = exec_fn(
        ["git", "tag", "-a", tag_name, "-m", message],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if res_ann.returncode == 0:
        return "annotated", True
    return "failed", False


def submit_opentimestamps(
    sha256_hex: str,
    calendar_url: str = "https://a.pool.opentimestamps.org/digest",
    http_client: httpx.Client | None = None,
    timeout_s: float = 15.0,
) -> bytes:
    """Submit raw 32-byte SHA-256 digest to an OpenTimestamps calendar and return `.ots` bytes."""
    digest_bytes = bytes.fromhex(sha256_hex)
    if len(digest_bytes) != 32:
        raise ValueError(f"Expected 32-byte SHA-256 hex digest, got {len(digest_bytes)} bytes.")

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=timeout_s)
    try:
        resp = client.post(
            calendar_url,
            content=digest_bytes,
            headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/vnd.opentimestamps.ots"},
        )
        resp.raise_for_status()
        return bytes(resp.content)
    finally:
        if own_client:
            client.close()


def export_zenodo_deposition(
    manifest: PreregistrationManifest,
    output_dir: str | Path,
    zenodo_token: str = "",
    sandbox: bool = True,
    http_client: httpx.Client | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write Zenodo deposition metadata JSON + manifest JSON; optionally create REST draft."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta_payload: dict[str, Any] = {
        "metadata": {
            "title": f"ExoMono Pre-Registration: {manifest.candidate_id} (TIC {manifest.tic_id})",
            "upload_type": "other",
            "description": (
                f"Pre-registered single-transit follow-up predictions for {manifest.candidate_id}. "
                f"SHA-256: {manifest.sha256}. Falsification criterion: {manifest.falsification_criterion}"
            ),
            "creators": [{"name": "ExoMono Pipeline"}],
            "keywords": ["exoplanets", "TESS", "Gaia DR4", "single-transit", "preregistration"],
            "notes": f"sha256={manifest.sha256}; config_hash={manifest.config_hash}; git={manifest.git_commit}",
        }
    }

    meta_path = out / f"{manifest.candidate_id}_zenodo_metadata.json"
    manifest_path = out / f"{manifest.candidate_id}_preregistration.json"
    meta_path.write_text(json.dumps(meta_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    upload_info: dict[str, Any] = {"uploaded": False, "metadata_path": str(meta_path)}
    if zenodo_token:
        base_url = (
            "https://sandbox.zenodo.org/api/deposit/depositions"
            if sandbox
            else "https://zenodo.org/api/deposit/depositions"
        )
        own_client = http_client is None
        client = http_client or httpx.Client(timeout=20.0)
        try:
            resp = client.post(
                base_url,
                json=meta_payload,
                headers={"Authorization": f"Bearer {zenodo_token}"},
            )
            resp.raise_for_status()
            body = resp.json()
            upload_info["uploaded"] = True
            upload_info["deposition_id"] = body.get("id")
            upload_info["deposition_url"] = body.get("links", {}).get("html")
        finally:
            if own_client:
                client.close()

    return meta_path, upload_info


def persist_preregistration(
    store: db.ExoMonoDB,
    manifest: PreregistrationManifest,
    sector: int = 0,
    ra_deg: float = 0.0,
    dec_deg: float = 0.0,
    run_id: str = "preregister",
    discovery_mode: str = "mode_b_blind",
) -> None:
    """Persist `PreregistrationManifest` to `ExoMonoDB.record_agent_review` with FK safety."""
    if store.get_target(manifest.tic_id) is None:
        store.upsert_target(
            db.TargetRecord(
                tic_id=manifest.tic_id,
                gaia_dr4_source_id=manifest.gaia_dr4_source_id,
                ra_deg=ra_deg,
                dec_deg=dec_deg,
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
            mode=discovery_mode,
            config_hash=manifest.config_hash,
            git_commit=manifest.git_commit,
        )

    if (
        store.connection.execute(
            "SELECT 1 FROM candidates WHERE candidate_id = ?", (manifest.candidate_id,)
        ).fetchone()
        is None
    ):
        store.insert_candidate(
            db.CandidateRecord(
                candidate_id=manifest.candidate_id,
                run_id=run_id,
                tic_id=manifest.tic_id,
                discovery_mode=discovery_mode,
                t0_btjd=manifest.t0_btjd,
                duration_hours=manifest.duration_hours,
                depth_ppm=manifest.depth_ppm,
                snr=10.0,
                sector=sector,
                status="CANDIDATE",
            )
        )

    store.record_agent_review(
        db.AgentReviewRecord(
            candidate_id=manifest.candidate_id,
            reviewer_role="preregister",
            disposition="PREREGISTERED",
            payload=manifest.model_dump(mode="json"),
            preregistration_sha256=manifest.sha256,
        )
    )
