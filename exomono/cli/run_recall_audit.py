"""CLI entrypoint for the 250-injection full-chain recall & per-guard false-kill audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from absl import app
from absl import flags
from absl import logging
import numpy as np
import pandas as pd

from exomono import config
from exomono.campaigns import pipeline_steps
from exomono.data import tess
from exomono.vet import pixel_vet

_N_INJECTIONS = flags.DEFINE_integer(
    "n_injections",
    250,
    "Number of physical Mandel-Agol transit injections to evaluate end-to-end.",
    lower_bound=1,
)
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir",
    "artifacts/recall_audit",
    "Output directory for JSON and Markdown recall audit reports.",
)
_MAX_LCS = flags.DEFINE_integer(
    "max_lcs",
    40,
    "Maximum number of cached (TIC, sector) light curves to sample as injection hosts.",
    lower_bound=1,
)
_OFFLINE = flags.DEFINE_boolean(
    "offline",
    False,
    "Use synthetic quiet light curves + synthetic TPF stamps instead of scanning cache_dir.",
)
_SEED = flags.DEFINE_integer(
    "seed",
    42,
    "Random seed for deterministic injection sampling.",
)


def _load_cached_lc_parquet(path: Path) -> tess.TessLightCurveData | None:
    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # pylint: disable=broad-except
        logging.warning("Failed to read cached LC %s: %s", path, exc)
        return None
    if "time_btjd" not in df.columns or "flux" not in df.columns or len(df) < 80:
        return None
    stem = path.stem  # e.g. s004_SPOC_120s or lc_tic12345_s14_SPOC_120s
    parts = stem.split("_")
    tic_id = 0
    sector = 0
    author = "SPOC"
    cadence_sec = 1800.0
    parent_name = path.parent.name
    if parent_name.startswith("tic_") and parent_name[4:].isdigit():
        tic_id = int(parent_name[4:])
    for p in parts:
        if p.startswith("tic") and p[3:].isdigit():
            tic_id = int(p[3:])
        elif p.startswith("s") and p[1:].isdigit():
            sector = int(p[1:])
        elif p.endswith("s") and p[:-1].isdigit():
            cadence_sec = float(p[:-1])
        elif p.upper() in ("SPOC", "TESS-SPOC", "QLP", "TGLC", "ELEANOR"):
            author = p.upper()
    if "tic_id" in df.columns and len(df) > 0 and tic_id == 0:
        tic_id = int(df["tic_id"].iloc[0])
    if "sector" in df.columns and len(df) > 0 and sector == 0:
        sector = int(df["sector"].iloc[0])
    if "author" in df.columns and len(df) > 0:
        author = str(df["author"].iloc[0])
    if "cadence_sec" in df.columns and len(df) > 0:
        cadence_sec = float(df["cadence_sec"].iloc[0])
    crowdsap = None
    if "crowdsap" in df.columns and len(df) > 0:
        cv = df["crowdsap"].iloc[0]
        if pd.notna(cv):
            crowdsap = float(cv)
    return tess.TessLightCurveData(
        tic_id=tic_id,
        sector=sector,
        author=author,
        cadence_sec=cadence_sec,
        crowdsap=crowdsap,
        time_btjd=df["time_btjd"].astype(float).tolist(),
        flux=df["flux"].astype(float).tolist(),
        flux_err=(
            df["flux_err"].astype(float).tolist()
            if "flux_err" in df.columns
            else [5e-4] * len(df)
        ),
        quality=(
            df["quality"].astype(int).tolist()
            if "quality" in df.columns
            else [0] * len(df)
        ),
    )


def _load_cached_tpf_fits(path: Path) -> dict[str, Any] | None:
    try:
        from astropy.io import fits  # pylint: disable=import-outside-toplevel
        from astropy.wcs import WCS  # pylint: disable=import-outside-toplevel

        with fits.open(path) as hdul:
            if len(hdul) < 2 or hdul[1].data is None:
                return None
            data = hdul[1].data
            tpf_t = np.asarray(data["TIME"], dtype=float)
            tpf_cube = np.asarray(data["FLUX"], dtype=float)
            tpf_q = (
                np.asarray(data["QUALITY"], dtype=np.int64)
                if "QUALITY" in data.names
                else np.zeros(tpf_t.size, dtype=np.int64)
            )
            valid = np.isfinite(tpf_t)
            if int(np.sum(valid)) < 50 or tpf_cube.ndim != 3:
                return None
            tpf_t = tpf_t[valid]
            tpf_cube = tpf_cube[valid]
            tpf_q = tpf_q[valid]
            n_r, n_c = tpf_cube.shape[1], tpf_cube.shape[2]
            t_col = float(0.5 * (n_c - 1))
            t_row = float(0.5 * (n_r - 1))
            ra_obj = hdul[0].header.get("RA_OBJ")
            dec_obj = hdul[0].header.get("DEC_OBJ")
            if ra_obj is not None and dec_obj is not None and len(hdul) >= 3:
                try:
                    w = WCS(hdul[2].header)
                    wc, wr = w.all_world2pix(float(ra_obj), float(dec_obj), 0)
                    wc_f, wr_f = float(wc), float(wr)
                    if np.isfinite(wc_f) and np.isfinite(wr_f) and 0.0 <= wc_f < n_c and 0.0 <= wr_f < n_r:
                        t_col, t_row = wc_f, wr_f
                except Exception:  # pylint: disable=broad-except
                    pass
            out: dict[str, Any] = {
                "tpf_cube": tpf_cube,
                "tpf_time_btjd": tpf_t,
                "tpf_quality": tpf_q,
                "target_col": t_col,
                "target_row": t_row,
            }
            tmag_raw = hdul[0].header.get("TESSMAG")
            if tmag_raw is not None:
                try:
                    tmag_f = float(tmag_raw)
                    if np.isfinite(tmag_f):
                        out["tmag"] = tmag_f
                except (TypeError, ValueError):
                    pass
            return out
    except Exception as exc:  # pylint: disable=broad-except
        logging.warning("Failed to load cached TPF %s: %s", path, exc)
        return None


def _build_synthetic_hosts(
    seed: int,
    n_hosts: int = 4,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    lcs: list[tuple[np.ndarray, np.ndarray]] = []
    contexts: list[dict[str, Any]] = []
    prf = pixel_vet.GaussianPrfModel()
    cc, rr = np.meshgrid(np.arange(11, dtype=float), np.arange(11, dtype=float))
    stamp = prf.evaluate(cc, rr, 5.0, 5.0)

    for idx in range(n_hosts):
        t = np.arange(1900.0 + 30.0 * idx, 1927.0 + 30.0 * idx, 0.5 / 24.0)
        f = 1.0 + rng.normal(0.0, 2.5e-4, size=t.size)
        q = np.zeros(t.size, dtype=np.int64)
        cube = (
            100.0
            + 50000.0 * stamp[None, :, :]
            + rng.normal(0.0, 5.0, size=(t.size, 11, 11))
        )
        sec_lc = tess.TessLightCurveData(
            tic_id=910000 + idx,
            sector=1,
            author="QLP",
            cadence_sec=1800.0,
            crowdsap=0.98,
            time_btjd=t.tolist(),
            flux=(1.0 + rng.normal(0.0, 3.0e-4, size=t.size)).tolist(),
            flux_err=[3.0e-4] * t.size,
            quality=[0] * t.size,
        )
        lcs.append((t, f))
        contexts.append(
            {
                "raw_time_btjd": t,
                "raw_quality": q,
                "raw_flux": f,
                "primary_author": "SPOC",
                "crowdsap": 0.98,
                "secondary_lc": sec_lc,
                "tpf_cube": cube,
                "tpf_time_btjd": t,
                "tpf_quality": q,
                "target_col": 5.0,
                "target_row": 5.0,
            }
        )
    return lcs, contexts


def load_cached_audit_hosts(
    cache_dir: str | Path,
    max_lcs: int = 40,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """Load cached TESS light curves + optional quality/TPF/secondary-pipeline contexts."""
    root = Path(cache_dir)
    lc_dir = root / "tier1" / "tess"
    tpf_dir = root / "tier2" / "tpf"
    if not lc_dir.exists():
        return [], []

    by_key: dict[tuple[int, int], list[tess.TessLightCurveData]] = {}
    for p in sorted(lc_dir.rglob("*.parquet")):
        # Parse (tic_id, sector) cheaply from path before reading Parquet so huge caches stay fast.
        parent_name = p.parent.name
        tic_hint = int(parent_name[4:]) if (parent_name.startswith("tic_") and parent_name[4:].isdigit()) else 0
        sec_hint = 0
        for tok in p.stem.split("_"):
            if tok.startswith("s") and tok[1:].isdigit():
                sec_hint = int(tok[1:])
                break
        if len(by_key) >= max_lcs * 2 and (tic_hint, sec_hint) not in by_key:
            continue
        lc = _load_cached_lc_parquet(p)
        if lc is None or lc.tic_id <= 0 or lc.sector <= 0:
            continue
        by_key.setdefault((lc.tic_id, lc.sector), []).append(lc)

    auth_rank = {"SPOC": 0, "TESS-SPOC": 1, "QLP": 2, "TGLC": 3, "ELEANOR": 4}
    lcs_out: list[tuple[np.ndarray, np.ndarray]] = []
    ctx_out: list[dict[str, Any]] = []

    for (tic_id, sector), group in sorted(by_key.items()):
        if len(lcs_out) >= max_lcs:
            break
        group.sort(key=lambda x: (auth_rank.get(x.author.upper(), 9), x.cadence_sec))
        primary = group[0]
        raw_t = np.asarray(primary.time_btjd, dtype=float)
        raw_f = np.asarray(primary.flux, dtype=float)
        raw_q = (
            np.asarray(primary.quality, dtype=np.int64)
            if len(primary.quality) == raw_t.size
            else np.zeros(raw_t.size, dtype=np.int64)
        )
        good = (
            tess.quality_good_mask(raw_q)
            & np.isfinite(raw_t)
            & np.isfinite(raw_f)
            & (raw_f > 0.0)
        )
        if int(np.sum(good)) < 120:
            continue
        t_g = raw_t[good]
        f_g = raw_f[good]
        ord_i = np.argsort(t_g)
        t_g = t_g[ord_i]
        f_g = f_g[ord_i]
        med_f = float(np.nanmedian(f_g))
        if not np.isfinite(med_f) or med_f <= 0.0:
            continue
        f_norm = f_g / med_f

        secondary_lc = None
        for cand_sec in group[1:]:
            if cand_sec.author.upper() != primary.author.upper():
                secondary_lc = cand_sec
                break

        ctx: dict[str, Any] = {
            "raw_time_btjd": raw_t,
            "raw_quality": raw_q,
            "raw_flux": raw_f / med_f,
            "primary_author": primary.author,
            "crowdsap": primary.crowdsap,
            "secondary_lc": secondary_lc,
        }
        if tpf_dir.exists():
            tpf_exact = tpf_dir / f"tic_{tic_id}_s{sector:03d}.fits"
            tpf_matches = [tpf_exact] if tpf_exact.exists() else sorted(tpf_dir.glob(f"*tic*{tic_id}_s*{sector}*.fits"))
            if tpf_matches:
                tpf_ctx = _load_cached_tpf_fits(tpf_matches[0])
                if tpf_ctx is not None:
                    ctx.update(tpf_ctx)

        lcs_out.append((t_g, f_norm))
        ctx_out.append(ctx)

    return lcs_out, ctx_out


def execute_recall_audit(
    output_dir: str | Path,
    cfg: config.PipelineConfig | None = None,
    cache_dir: str | Path = "cache",
    n_injections: int = 250,
    max_lcs: int = 40,
    offline: bool = False,
    seed: int = 42,
) -> pipeline_steps.FullChainAuditReport:
    """Run full-chain injection-recovery recall audit and write JSON + Markdown reports."""
    cfg = cfg or config.PipelineConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lcs: list[tuple[np.ndarray, np.ndarray]] = []
    contexts: list[dict[str, Any]] = []
    source_label = "synthetic"
    if not offline:
        lcs, contexts = load_cached_audit_hosts(cache_dir=cache_dir, max_lcs=max_lcs)
        if lcs:
            source_label = f"cached:{cache_dir}"
    if not lcs:
        lcs, contexts = _build_synthetic_hosts(seed=seed)
        source_label = "synthetic"

    n_with_tpf = sum(1 for c in contexts if c.get("tpf_cube") is not None)
    n_with_sec = sum(1 for c in contexts if c.get("secondary_lc") is not None)
    n_with_qual = sum(1 for c in contexts if c.get("raw_quality") is not None)

    report = pipeline_steps.run_full_chain_injection_recovery(
        lightcurves=lcs,
        n_injections=n_injections,
        cfg=cfg,
        seed=seed,
        extra_contexts=contexts,
    )
    payload = report.model_dump(mode="json")
    payload["host_source"] = source_label
    payload["n_hosts"] = len(lcs)
    payload["n_hosts_with_quality"] = n_with_qual
    payload["n_hosts_with_tpf"] = n_with_tpf
    payload["n_hosts_with_secondary_pipeline"] = n_with_sec

    (out_dir / "full_chain_recall_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_lines = [
        "# Full-Chain Injection-Recovery Recall Audit",
        "",
        f"- **Host Source:** `{source_label}` (`n_hosts={len(lcs)}`, quality=`{n_with_qual}`, TPF=`{n_with_tpf}`, cross-pipeline=`{n_with_sec}`)",
        f"- **Total Injections:** `{report.n_injections}` | **MF Detected:** `{report.n_mf_detected}` (`{100.0 * report.mf_recall:.1f}%`)",
        f"- **End-to-End Survived:** `{report.n_gauntlet_survived}` (`{100.0 * report.end_to_end_recall:.1f}%`)",
        f"- **SNR > 10 Detected / Survived:** `{report.snr_gt_10_detected}` / `{report.snr_gt_10_survived}` (`{100.0 * report.snr_gt_10_recall:.1f}%`)",
        "",
        "## Per-Guard False-Kill Breakdown",
        "",
        "| Guard | Fail Count | Fail Rate (of MF Detected) |",
        "| :--- | ---: | ---: |",
    ]
    if report.per_guard_fail_counts:
        for gname, cnt in sorted(report.per_guard_fail_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            rate = report.per_guard_fail_rates.get(gname, 0.0)
            md_lines.append(f"| `{gname}` | {cnt} | {100.0 * rate:.2f}% |")
    else:
        md_lines.append("| *(none)* | 0 | 0.00% |")

    (out_dir / "full_chain_recall_audit.md").write_text(
        "\n".join(md_lines) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str]) -> None:
    del argv
    cfg = config.load_config_from_flags()
    rep = execute_recall_audit(
        output_dir=_OUTPUT_DIR.value,
        cfg=cfg,
        cache_dir=cfg.cache_dir,
        n_injections=int(_N_INJECTIONS.value),
        max_lcs=int(_MAX_LCS.value),
        offline=bool(_OFFLINE.value),
        seed=int(_SEED.value),
    )
    print(
        f"Full-chain recall audit complete: "
        f"MF={rep.n_mf_detected}/{rep.n_injections} ({100.0 * rep.mf_recall:.1f}%), "
        f"End-to-end={rep.n_gauntlet_survived}/{rep.n_injections} ({100.0 * rep.end_to_end_recall:.1f}%), "
        f"SNR>10={rep.snr_gt_10_survived}/{rep.snr_gt_10_detected} ({100.0 * rep.snr_gt_10_recall:.1f}%)"
    )


if __name__ == "__main__":
    app.run(main)
