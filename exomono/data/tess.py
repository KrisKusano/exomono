"""NASA TESS light-curve, TPF/TESScut, sector-visibility, and quality-flag client.

Always imports `lightkurve.utils.TessQualityFlags` rather than hardcoding
bitmasks:
- Bit 5 (value 16): Argabrightening
- Bit 6 (value 32): Reaction Wheel Desaturation (momentum dump)
- Bit 8 (value 128): Manual Exclude
- Bit 12 (value 2048): Straylight
- Bit 13 (value 4096): Scattered Light (SPOC)
"""

from __future__ import annotations

from concurrent import futures
import io
import json
from pathlib import Path
import threading
from typing import Callable, Sequence, TypeVar

from absl import logging
from astropy.io import fits
import httpx
import lightkurve as lk
from lightkurve.utils import TessQualityFlags
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from exomono.constants import (
    FLAG_ARGABRIGHTENING,
    FLAG_DESAT,
    FLAG_MANUAL_EXCLUDE,
    FLAG_STRAYLIGHT,
)
from exomono.storage.cache_manager import CacheTier, TieredCacheManager

# Runtime sanity check against lightkurve.utils.TessQualityFlags.
assert FLAG_ARGABRIGHTENING == int(TessQualityFlags.Argabrightening)
assert FLAG_DESAT == int(TessQualityFlags.Desat)
assert FLAG_MANUAL_EXCLUDE == int(TessQualityFlags.ManualExclude)
assert FLAG_STRAYLIGHT == int(TessQualityFlags.Straylight)
FLAG_DEFAULT_BITMASK = int(TessQualityFlags.DEFAULT_BITMASK)


class TessSectorVisibility(BaseModel):
    """TESS sector, camera, and CCD placement for a sky coordinate."""

    sector: int
    camera: int
    ccd: int
    col_pix: float
    row_pix: float


class TessLightCurveData(BaseModel):
    """Standardized TESS light-curve arrays cached as Tier-1 Parquet."""

    tic_id: int
    sector: int
    author: str
    cadence_sec: float
    time_btjd: list[float]
    flux: list[float]
    flux_err: list[float]
    sap_flux: list[float] = Field(default_factory=list)
    sap_bkg: list[float] = Field(default_factory=list)
    quality: list[int] = Field(default_factory=list)
    mom_centr1: list[float] = Field(default_factory=list)
    mom_centr2: list[float] = Field(default_factory=list)
    pos_corr1: list[float] = Field(default_factory=list)
    pos_corr2: list[float] = Field(default_factory=list)
    crowdsap: float | None = None

    def to_dataframe(self) -> pd.DataFrame:
        n = len(self.time_btjd)
        data: dict[str, object] = {
            "time_btjd": self.time_btjd,
            "flux": self.flux,
            "flux_err": self.flux_err,
            "quality": self.quality if len(self.quality) == n else [0] * n,
        }
        for col in (
            "sap_flux",
            "sap_bkg",
            "mom_centr1",
            "mom_centr2",
            "pos_corr1",
            "pos_corr2",
        ):
            vals = getattr(self, col)
            if len(vals) == n:
                data[col] = vals
        if self.crowdsap is not None and np.isfinite(self.crowdsap) and 0.0 < float(self.crowdsap) <= 1.0:
            data["crowdsap"] = [float(self.crowdsap)] * n
        return pd.DataFrame(data)


def extract_momentum_dump_times(
    time_btjd: Sequence[float] | np.ndarray,
    quality: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return BTJD timestamps flagged with TessQualityFlags.Desat (Bit 6 = 32)."""
    t = np.asarray(time_btjd, dtype=float)
    q = np.asarray(quality, dtype=np.int64)
    mask = (q & FLAG_DESAT) != 0
    return t[mask]


def extract_argabrightening_times(
    time_btjd: Sequence[float] | np.ndarray,
    quality: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return BTJD timestamps flagged with TessQualityFlags.Argabrightening (Bit 5 = 16)."""
    t = np.asarray(time_btjd, dtype=float)
    q = np.asarray(quality, dtype=np.int64)
    mask = (q & FLAG_ARGABRIGHTENING) != 0
    return t[mask]


def quality_good_mask(
    quality: Sequence[int] | np.ndarray,
    bitmask: int = FLAG_DEFAULT_BITMASK,
) -> np.ndarray:
    """Return boolean mask of cadences passing the given TESS quality bitmask."""
    q = np.asarray(quality, dtype=np.int64)
    return (q & bitmask) == 0


def predict_tess_sectors(ra_deg: float, dec_deg: float) -> list[TessSectorVisibility]:
    """Use `tess-point` to list all TESS sectors/cameras/CCDs covering (RA, Dec)."""
    from tess_stars2px import tess_stars2px_function_entry

    (
        _out_id,
        _out_ecl_lon,
        _out_ecl_lat,
        out_sec,
        out_cam,
        out_ccd,
        out_col,
        out_row,
        _scinfo,
    ) = tess_stars2px_function_entry(0, ra_deg, dec_deg)

    vis: list[TessSectorVisibility] = []
    for sec, cam, ccd, col, row in zip(out_sec, out_cam, out_ccd, out_col, out_row):
        if int(sec) < 0:
            continue
        vis.append(
            TessSectorVisibility(
                sector=int(sec),
                camera=int(cam),
                ccd=int(ccd),
                col_pix=float(col),
                row_pix=float(row),
            )
        )
    return sorted(vis, key=lambda v: v.sector)


def _safe_float_column(lc: lk.LightCurve, name: str) -> list[float]:
    if name not in lc.colnames:
        return []
    arr = np.asarray(lc[name].value, dtype=float)
    return [float(x) if np.isfinite(x) else float("nan") for x in arr]


_T = TypeVar("_T")

DEFAULT_MAST_TIMEOUT_SEC = 30.0
DEFAULT_TARGET_FETCH_TIMEOUT_SEC = 90.0
MAST_INVOKE_URL = "https://mast.stsci.edu/api/v0/invoke"
MAST_DOWNLOAD_URL = "https://mast.stsci.edu/api/v0.1/Download/file"
# Serialize non-thread-safe astroquery.mast / lightkurve global session & cache I/O.
_LIGHTKURVE_LOCK = threading.Lock()


def _fits_bytes_to_lc_data(
    fits_bytes: bytes,
    tic_id: int,
    sector: int,
    author: str,
    cadence_sec: float,
) -> TessLightCurveData | None:
    """Parse a TESS SPOC / TESS-SPOC / QLP / TGLC FITS light curve directly from bytes."""
    with fits.open(io.BytesIO(fits_bytes), memmap=False) as hdul:
        if len(hdul) < 2 or hdul[1].data is None:
            return None
        data = hdul[1].data
        cols = {str(n).upper(): str(n) for n in data.names}
        if "TIME" not in cols:
            return None
        time_arr = np.asarray(data[cols["TIME"]], dtype=float)
        # Prefer PDCSAP_FLUX (SPOC/TESS-SPOC), then KSPSAP_FLUX / SAP_FLUX (QLP), then CAL_PSF_FLUX (TGLC)
        flux_col = next(
            (cols[c] for c in ("PDCSAP_FLUX", "KSPSAP_FLUX", "CAL_PSF_FLUX", "SAP_FLUX", "FLUX") if c in cols),
            None,
        )
        if flux_col is None:
            return None
        flux_arr = np.asarray(data[flux_col], dtype=float)
        err_col = next(
            (cols[c] for c in ("PDCSAP_FLUX_ERR", "KSPSAP_FLUX_ERR", "SAP_FLUX_ERR", "FLUX_ERR") if c in cols),
            None,
        )
        if err_col is not None:
            err_arr = np.asarray(data[err_col], dtype=float)
        else:
            med = float(np.nanmedian(flux_arr)) if flux_arr.size else 1.0
            mad = 1.4826 * float(np.nanmedian(np.abs(flux_arr - med))) if flux_arr.size else 1e-3
            err_arr = np.full_like(flux_arr, max(mad, 1e-6))

        qual_col = cols.get("QUALITY")
        qual_arr = (
            np.asarray(data[qual_col], dtype=np.int64)
            if qual_col is not None
            else np.zeros(time_arr.size, dtype=np.int64)
        )

        def _opt_col(key: str) -> list[float]:
            cname = cols.get(key)
            if cname is None:
                return []
            arr = np.asarray(data[cname], dtype=float)
            return [float(x) if np.isfinite(x) else float("nan") for x in arr]

        crowdsap_val: float | None = None
        for hdu_idx in (1, 0):
            raw_cs = hdul[hdu_idx].header.get("CROWDSAP")
            if raw_cs is not None:
                try:
                    cs_f = float(raw_cs)
                    if np.isfinite(cs_f) and 0.0 < cs_f <= 1.0:
                        crowdsap_val = cs_f
                        break
                except (TypeError, ValueError):
                    continue

        return TessLightCurveData(
            tic_id=int(tic_id),
            sector=int(sector),
            author=author,
            cadence_sec=float(cadence_sec),
            time_btjd=[float(x) if np.isfinite(x) else float("nan") for x in time_arr],
            flux=[float(x) if np.isfinite(x) else float("nan") for x in flux_arr],
            flux_err=[float(x) if np.isfinite(x) else float("nan") for x in err_arr],
            quality=[int(x) for x in qual_arr],
            sap_bkg=_opt_col("SAP_BKG"),
            pos_corr1=_opt_col("POS_CORR1"),
            pos_corr2=_opt_col("POS_CORR2"),
            crowdsap=crowdsap_val,
        )


def _configure_mast_timeouts(timeout_sec: float = DEFAULT_MAST_TIMEOUT_SEC) -> None:
    """Cap astroquery.mast HTTP timeouts so a stuck MAST endpoint cannot hang forever."""
    try:
        from astroquery.mast import Catalogs, Observations, Tesscut  # type: ignore[import-untyped]

        Observations.TIMEOUT = int(timeout_sec)
        Catalogs.TIMEOUT = int(timeout_sec)
        Tesscut.TIMEOUT = int(timeout_sec)
    except Exception:  # pylint: disable=broad-except
        pass


def _run_with_timeout(fn: Callable[[], _T], timeout_sec: float | None, label: str) -> _T:
    """Execute `fn()` under a hard wall-clock timeout guard using a daemon thread."""
    if timeout_sec is None or timeout_sec <= 0.0:
        return fn()
    import threading

    result_box: list[_T] = []
    exc_box: list[BaseException] = []

    def _target() -> None:
        try:
            result_box.append(fn())
        except BaseException as exc:  # pylint: disable=broad-except
            exc_box.append(exc)

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout=float(timeout_sec))
    if t.is_alive():
        raise TimeoutError(f"{label} exceeded {timeout_sec:.1f}s timeout guard.")
    if exc_box:
        raise exc_box[0]
    return result_box[0]


class TessClient:
    """Fetches and caches TESS light curves (Tier 1) and TPFs (Tier 2)."""

    def __init__(
        self,
        cache: TieredCacheManager | None = None,
        mast_timeout_sec: float = DEFAULT_MAST_TIMEOUT_SEC,
        per_target_timeout_sec: float | None = DEFAULT_TARGET_FETCH_TIMEOUT_SEC,
        prefer_direct_mast: bool = True,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._cache = cache
        self._mast_timeout_sec = float(mast_timeout_sec)
        self._per_target_timeout_sec = per_target_timeout_sec
        self._prefer_direct_mast = bool(prefer_direct_mast)
        self._http = http_client
        _configure_mast_timeouts(mast_timeout_sec)

    def _fetch_lightcurves_direct_mast(
        self,
        tic_id: int,
        authors: Sequence[str],
        sectors: Sequence[int] | None,
        use_cache: bool,
        deduplicate_per_sector: bool,
    ) -> list[TessLightCurveData]:
        """Fast direct MAST CAOM Filtered API + FITS download (bypasses slow lightkurve Mashup)."""
        if sectors is not None and len(sectors) == 0:
            return []
        sector_set = {int(s) for s in sectors} if sectors is not None else None
        filters: list[dict[str, object]] = [
            {"paramName": "obs_collection", "values": ["TESS", "HLSP"]},
            {"paramName": "target_name", "values": [str(int(tic_id))]},
            {"paramName": "dataproduct_type", "values": ["timeseries"]},
        ]

        req = {
            "service": "Mast.Caom.Filtered",
            "format": "json",
            "params": {
                "columns": "obs_id,t_exptime,provenance_name,sequence_number,dataURL",
                "filters": filters,
            },
            "pagesize": 500,
            "page": 1,
        }
        own_http = self._http is None
        cli = self._http or httpx.Client(timeout=self._mast_timeout_sec, follow_redirects=True)
        try:
            resp = cli.post(MAST_INVOKE_URL, data={"request": json.dumps(req)})
            resp.raise_for_status()
            rows = resp.json().get("data", [])
            if not rows:
                return []

            author_rank = {a.upper(): rank for rank, a in enumerate(authors)}
            candidates: list[tuple[tuple[int, int, float], int, str, float, str]] = []
            for row in rows:
                prov = str(row.get("provenance_name") or "").strip()
                data_url = str(row.get("dataURL") or "").strip()
                if not data_url or not data_url.lower().endswith(".fits"):
                    continue
                rank = author_rank.get(prov.upper())
                if rank is None:
                    continue
                seq_val = row.get("sequence_number")
                try:
                    sec = int(seq_val) if seq_val is not None else _parse_sector_number(str(row.get("obs_id") or ""))
                except (TypeError, ValueError):
                    sec = _parse_sector_number(str(row.get("obs_id") or ""))
                if sec <= 0:
                    continue
                if sector_set is not None and sec not in sector_set:
                    continue
                try:
                    cad = float(row.get("t_exptime") or 0.0)
                except (TypeError, ValueError):
                    cad = 0.0
                cad_pref = 0 if abs(cad - 120.0) < 5.0 else (1 if cad > 0.0 else 2)
                sort_key = (rank, cad_pref, cad if cad > 0.0 else 1e9)
                candidates.append((sort_key, sec, prov, cad, data_url))

            if deduplicate_per_sector:
                best_by_sec: dict[int, tuple[tuple[int, int, float], int, str, float, str]] = {}
                for item in candidates:
                    s_num = item[1]
                    prev = best_by_sec.get(s_num)
                    if prev is None or item[0] < prev[0]:
                        best_by_sec[s_num] = item
                selected = [best_by_sec[s] for s in sorted(best_by_sec)]
            else:
                selected = candidates

            results: list[TessLightCurveData] = []
            for _key, sector, author, cadence_sec, data_url in selected:
                cache_key = f"tess_lc_tic{tic_id}_s{sector}_{author}_{int(cadence_sec)}s"
                if use_cache and self._cache is not None:
                    cached = self._cache.get_path(cache_key)
                    if cached is not None:
                        df = pd.read_parquet(cached)
                        results.append(
                            _dataframe_to_lc_data(df, tic_id, sector, author, cadence_sec)
                        )
                        continue

                dl_resp = cli.get(MAST_DOWNLOAD_URL, params={"uri": data_url})
                dl_resp.raise_for_status()
                lc_data = _fits_bytes_to_lc_data(
                    dl_resp.content, tic_id=tic_id, sector=sector, author=author, cadence_sec=cadence_sec
                )
                if lc_data is None:
                    continue
                if self._cache is not None:
                    buf = io.BytesIO()
                    lc_data.to_dataframe().to_parquet(buf, index=False)
                    self._cache.put_bytes(
                        cache_key,
                        f"tess/tic_{tic_id}/s{sector:03d}_{author}_{int(cadence_sec)}s.parquet",
                        buf.getvalue(),
                        tier=CacheTier.TIER1_PINNED,
                    )
                results.append(lc_data)
            return results
        finally:
            if own_http:
                cli.close()

    def fetch_lightcurves(
        self,
        tic_id: int,
        authors: Sequence[str] = ("SPOC", "TESS-SPOC", "QLP", "TGLC"),
        sectors: Sequence[int] | None = None,
        use_cache: bool = True,
        deduplicate_per_sector: bool = True,
        timeout_sec: float | None = None,
    ) -> list[TessLightCurveData]:
        """Search MAST for TESS light curves of `tic_id`, caching as Tier-1 Parquet.

        When `prefer_direct_mast=True` (default), uses the direct MAST CAOM Filtered API
        and FITS download (~1-2s/star, bypassing slow lightkurve Mashup queries).
        When `deduplicate_per_sector=True` (default), selects only the single highest-priority
        author (following `authors` order, preferring 120s cadence on ties) per sector *before*
        calling `download()`, avoiding 3-4x redundant MAST downloads.
        """
        if self._prefer_direct_mast:
            try:
                return self._fetch_lightcurves_direct_mast(
                    tic_id=tic_id,
                    authors=authors,
                    sectors=sectors,
                    use_cache=use_cache,
                    deduplicate_per_sector=deduplicate_per_sector,
                )
            except httpx.TimeoutException as exc:
                raise TimeoutError(
                    f"Direct MAST CAOM fetch timed out for TIC {tic_id} ({exc})."
                ) from exc
            except Exception as exc:  # pylint: disable=broad-except
                logging.warning(
                    "Direct MAST CAOM fetch failed for TIC %d (%s); falling back to lightkurve.",
                    tic_id,
                    exc,
                )
        eff_timeout = self._per_target_timeout_sec if timeout_sec is None else timeout_sec
        results: list[TessLightCurveData] = []
        with _LIGHTKURVE_LOCK:
            search = _run_with_timeout(
                lambda: lk.search_lightcurve(
                    f"TIC {tic_id}",
                    mission="TESS",
                    sector=list(sectors) if sectors is not None else None,
                ),
                eff_timeout,
                f"TESS LC search TIC {tic_id}",
            )
        if len(search) == 0:
            logging.info("No TESS light curves found for TIC %d.", tic_id)
            return results

        author_rank = {a.upper(): rank for rank, a in enumerate(authors)}
        candidates: list[tuple[tuple[int, int, float], int, str, float, object]] = []
        for idx in range(len(search)):
            row = search[idx]
            author = str(row.author[0]) if len(row.author) else "UNKNOWN"
            rank = author_rank.get(author.upper())
            if rank is None:
                continue
            mission_str = str(row.mission[0]) if len(row.mission) else ""
            sector = _parse_sector_number(mission_str)
            cadence_sec = float(row.exptime[0].value) if len(row.exptime) else 0.0
            # Prefer author order first, then 120s SPOC cadence over 20s/1800s, then shorter cadence
            cad_pref = 0 if abs(cadence_sec - 120.0) < 5.0 else (1 if cadence_sec > 0.0 else 2)
            sort_key = (rank, cad_pref, cadence_sec if cadence_sec > 0.0 else 1e9)
            candidates.append((sort_key, sector, author, cadence_sec, row))

        if deduplicate_per_sector:
            best_by_sector: dict[int, tuple[tuple[int, int, float], int, str, float, object]] = {}
            for item in candidates:
                sec = item[1]
                prev = best_by_sector.get(sec)
                if prev is None or item[0] < prev[0]:
                    best_by_sector[sec] = item
            selected = [best_by_sector[s] for s in sorted(best_by_sector)]
        else:
            selected = candidates

        for _key, sector, author, cadence_sec, row in selected:
            cache_key = f"tess_lc_tic{tic_id}_s{sector}_{author}_{int(cadence_sec)}s"

            if use_cache and self._cache is not None:
                cached = self._cache.get_path(cache_key)
                if cached is not None:
                    df = pd.read_parquet(cached)
                    results.append(
                        _dataframe_to_lc_data(df, tic_id, sector, author, cadence_sec)
                    )
                    continue

            with _LIGHTKURVE_LOCK:
                lc = _run_with_timeout(
                    lambda r=row: r.download(quality_bitmask=0),  # type: ignore[attr-defined]
                    eff_timeout,
                    f"TESS LC download TIC {tic_id} S{sector} ({author})",
                )
            if lc is None:
                continue
            lc_data = _lightkurve_to_lc_data(lc, tic_id, sector, author, cadence_sec)
            if self._cache is not None:
                buf = io.BytesIO()
                lc_data.to_dataframe().to_parquet(buf, index=False)
                self._cache.put_bytes(
                    cache_key,
                    f"tess/tic_{tic_id}/s{sector:03d}_{author}_{int(cadence_sec)}s.parquet",
                    buf.getvalue(),
                    tier=CacheTier.TIER1_PINNED,
                )
            results.append(lc_data)
        return results

    def _fetch_tpf_direct_mast(
        self,
        tic_id: int,
        sector: int,
        cache_key: str,
    ) -> tuple[bool, Path | None]:
        """Try direct MAST CAOM lookup for SPOC `_tp.fits` (returns `(has_spoc, cached_path)`)."""
        req = {
            "service": "Mast.Caom.Filtered",
            "format": "json",
            "params": {
                "columns": "obs_id,t_exptime,provenance_name,sequence_number,dataURL",
                "filters": [
                    {"paramName": "obs_collection", "values": ["TESS"]},
                    {"paramName": "target_name", "values": [str(int(tic_id))]},
                    {"paramName": "dataproduct_type", "values": ["timeseries"]},
                ],
            },
            "pagesize": 500,
            "page": 1,
        }
        own_http = self._http is None
        cli = self._http or httpx.Client(timeout=self._mast_timeout_sec, follow_redirects=True)
        try:
            resp = cli.post(MAST_INVOKE_URL, data={"request": json.dumps(req)})
            resp.raise_for_status()
            rows = resp.json().get("data", [])
            tp_candidates: list[tuple[int, str]] = []
            for row in rows:
                if str(row.get("provenance_name") or "").strip().upper() != "SPOC":
                    continue
                seq_val = row.get("sequence_number")
                try:
                    sec = int(seq_val) if seq_val is not None else _parse_sector_number(str(row.get("obs_id") or ""))
                except (TypeError, ValueError):
                    sec = _parse_sector_number(str(row.get("obs_id") or ""))
                if sec != int(sector):
                    continue
                data_url = str(row.get("dataURL") or "").strip()
                if data_url.endswith("_lc.fits"):
                    tp_candidates.append((0, data_url[:-8] + "_tp.fits"))
                elif data_url.endswith("-lc.fits"):
                    tp_candidates.append((1, data_url[:-8] + "-tp.fits"))
            if not tp_candidates:
                return False, None
            tp_candidates.sort(key=lambda x: x[0])
            tp_uri = tp_candidates[0][1]
            dl_resp = cli.get(MAST_DOWNLOAD_URL, params={"uri": tp_uri})
            dl_resp.raise_for_status()
            if self._cache is not None:
                return True, self._cache.put_bytes(
                    cache_key,
                    f"tpf/tic_{tic_id}_s{sector:03d}.fits",
                    dl_resp.content,
                    tier=CacheTier.TIER2_LRU,
                )
            return True, None
        finally:
            if own_http:
                cli.close()

    def fetch_tpf_path(
        self,
        tic_id: int,
        sector: int,
        cutout_size: int = 11,
        use_cache: bool = True,
        timeout_sec: float | None = None,
    ) -> Path | None:
        """Download a SPOC TPF or TESScut FFI cutout into the Tier-2 LRU cache."""
        cache_key = f"tess_tpf_tic{tic_id}_s{sector}_sz{cutout_size}"
        if use_cache and self._cache is not None:
            cached = self._cache.get_path(cache_key)
            if cached is not None:
                return cached

        eff_timeout = self._per_target_timeout_sec if timeout_sec is None else timeout_sec
        skip_spoc_search = False
        if self._prefer_direct_mast:
            try:
                has_spoc, cached_path = self._fetch_tpf_direct_mast(tic_id, sector, cache_key)
                if has_spoc:
                    return cached_path
                skip_spoc_search = True
            except httpx.TimeoutException as exc:
                logging.warning(
                    "Direct MAST TPF fetch timed out for TIC %d S%d (%s); skipping SPOC lightkurve fallback.",
                    tic_id,
                    sector,
                    exc,
                )
                return None
            except Exception as exc:  # pylint: disable=broad-except
                logging.warning(
                    "Direct MAST TPF fetch failed for TIC %d S%d (%s); falling back to lightkurve.",
                    tic_id,
                    sector,
                    exc,
                )

        def _download_tpf():
            with _LIGHTKURVE_LOCK:
                if not skip_spoc_search:
                    search = lk.search_targetpixelfile(
                        f"TIC {tic_id}", mission="TESS", sector=sector
                    )
                    if len(search) > 0:
                        return search[0].download(quality_bitmask=0)
                cut_search = lk.search_tesscut(f"TIC {tic_id}", sector=sector)
                if len(cut_search) > 0:
                    return cut_search[0].download(cutout_size=cutout_size)
                return None

        tpf = _run_with_timeout(
            _download_tpf, eff_timeout, f"TESS TPF fetch TIC {tic_id} S{sector}"
        )
        if tpf is None:
            logging.info("No TPF or TESScut found for TIC %d sector %d.", tic_id, sector)
            return None

        if self._cache is not None:
            buf = io.BytesIO()
            tpf.to_fits(output_fn=buf, overwrite=True)
            return self._cache.put_bytes(
                cache_key,
                f"tpf/tic_{tic_id}_s{sector:03d}.fits",
                buf.getvalue(),
                tier=CacheTier.TIER2_LRU,
            )
        return None


def _parse_sector_number(mission_str: str) -> int:
    for token in mission_str.split():
        if token.isdigit():
            return int(token)
    import re
    m = re.search(r"(?:^|[_-])s(\d{1,4})(?:$|[_-])", mission_str, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    return -1


def _lightkurve_to_lc_data(
    lc: lk.LightCurve,
    tic_id: int,
    sector: int,
    author: str,
    cadence_sec: float,
) -> TessLightCurveData:
    time_arr = np.asarray(lc.time.value, dtype=float)
    flux_arr = np.asarray(lc.flux.value, dtype=float)
    err_arr = (
        np.asarray(lc.flux_err.value, dtype=float)
        if lc.flux_err is not None
        else np.full_like(flux_arr, np.nan)
    )
    qual_arr = (
        np.asarray(lc["quality"].value, dtype=np.int64)
        if "quality" in lc.colnames
        else np.zeros(len(time_arr), dtype=np.int64)
    )
    crowdsap_val: float | None = None
    raw_cs = getattr(lc, "meta", {}).get("CROWDSAP") if hasattr(lc, "meta") else None
    if raw_cs is not None:
        try:
            cs_f = float(raw_cs)
            if np.isfinite(cs_f) and 0.0 < cs_f <= 1.0:
                crowdsap_val = cs_f
        except (TypeError, ValueError):
            pass
    return TessLightCurveData(
        tic_id=tic_id,
        sector=sector,
        author=author,
        cadence_sec=cadence_sec,
        time_btjd=[float(x) for x in time_arr],
        flux=[float(x) if np.isfinite(x) else float("nan") for x in flux_arr],
        flux_err=[float(x) if np.isfinite(x) else float("nan") for x in err_arr],
        sap_flux=_safe_float_column(lc, "sap_flux"),
        sap_bkg=_safe_float_column(lc, "sap_bkg"),
        quality=[int(q) for q in qual_arr],
        mom_centr1=_safe_float_column(lc, "mom_centr1"),
        mom_centr2=_safe_float_column(lc, "mom_centr2"),
        pos_corr1=_safe_float_column(lc, "pos_corr1"),
        pos_corr2=_safe_float_column(lc, "pos_corr2"),
        crowdsap=crowdsap_val,
    )


def _dataframe_to_lc_data(
    df: pd.DataFrame,
    tic_id: int,
    sector: int,
    author: str,
    cadence_sec: float,
) -> TessLightCurveData:
    def _col_float(name: str) -> list[float]:
        return [float(x) for x in df[name].to_numpy()] if name in df.columns else []

    crowdsap_val: float | None = None
    if "crowdsap" in df.columns and len(df) > 0:
        arr_cs = df["crowdsap"].to_numpy(dtype=float)
        fin_cs = arr_cs[np.isfinite(arr_cs) & (arr_cs > 0.0) & (arr_cs <= 1.0)]
        if fin_cs.size > 0:
            crowdsap_val = float(fin_cs[0])

    return TessLightCurveData(
        tic_id=tic_id,
        sector=sector,
        author=author,
        cadence_sec=cadence_sec,
        time_btjd=[float(x) for x in df["time_btjd"].to_numpy()],
        flux=[float(x) for x in df["flux"].to_numpy()],
        flux_err=[float(x) for x in df["flux_err"].to_numpy()],
        sap_flux=_col_float("sap_flux"),
        sap_bkg=_col_float("sap_bkg"),
        quality=[int(x) for x in df["quality"].to_numpy()] if "quality" in df.columns else [],
        mom_centr1=_col_float("mom_centr1"),
        mom_centr2=_col_float("mom_centr2"),
        pos_corr1=_col_float("pos_corr1"),
        pos_corr2=_col_float("pos_corr2"),
        crowdsap=crowdsap_val,
    )
