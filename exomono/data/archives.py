"""Multi-survey archival, novelty, known-EB, and SkyBoT asteroid connectors.

Encodes verified survey saturation and photometric precision limits so
downstream archival period exclusion is strictly SNR-aware.
"""

from __future__ import annotations

import csv
import io
import math
import threading
from typing import Any

from absl import logging
import httpx
import numpy as np
from pydantic import BaseModel, Field

from exomono.constants import BTJD_OFFSET

NASA_EXOPLANET_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
VIZIER_TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
VIZIER_ASU_FALLBACK_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
EXOFOP_TARGET_URL = "https://exofop.ipac.caltech.edu/tess/target.php"
EXOFOP_CTOI_DOWNLOAD_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php"
ZTF_LIGHTCURVE_URL = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
ASASSN_SKYPATROL_URL = "https://asas-sn.osu.edu/photometry"
DASCH_API_URL = "https://starglass.cfa.harvard.edu/dasch/api/v1/lightcurve"
ESO_TAP_URL = "https://archive.eso.org/tap_obs/sync"
SIMBAD_TAP_URLS = (
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.harvard.edu/simbad/sim-tap/sync",
)
SKYBOT_CONE_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
SCIX_SEARCH_URL = "https://api.adsabs.harvard.edu/v1/search/query"

# Known-EB, monotransit, duotransit, and acceleration VizieR catalogs.
VIZIER_CATALOGS = {
    "tess_eb_prsa2022": "J/ApJS/258/16/tess-ebs",
    "gaia_veb_mowlavi2023": "I/358/veb",
    "aavso_vsx": "B/vsx/vsx",
    "pht_eisner2021": "J/MNRAS/501/4669/table2",
    "hawthorn2024_duotransits": "J/MNRAS/528/1841/table1",
    "hgca_brandt2021": "J/ApJS/254/42/table4",
}


class ArchiveSurveySpec(BaseModel):
    """Photometric survey operating regime for SNR-aware archival exclusion."""

    name: str
    bright_saturation_mag: float
    faint_limit_mag: float
    typical_precision_ppm: float
    suitable_for_planet_exclusion: bool
    notes: str


ARCHIVAL_SURVEYS: tuple[ArchiveSurveySpec, ...] = (
    ArchiveSurveySpec(
        name="Gaia_DR4_EpochPhot",
        bright_saturation_mag=3.0,
        faint_limit_mag=20.5,
        typical_precision_ppm=1500.0,
        suitable_for_planet_exclusion=True,
        notes="Sparse 66-month baseline; check every predicted conjunction.",
    ),
    ArchiveSurveySpec(
        name="SuperWASP",
        bright_saturation_mag=8.0,
        faint_limit_mag=13.5,
        typical_precision_ppm=5000.0,
        suitable_for_planet_exclusion=True,
        notes="Multi-year bright-star coverage; ~0.5-1% precision for giant planets.",
    ),
    ArchiveSurveySpec(
        name="KELT",
        bright_saturation_mag=7.5,
        faint_limit_mag=11.5,
        typical_precision_ppm=5000.0,
        suitable_for_planet_exclusion=True,
        notes="Bright stars (V=8-11), long multi-year baseline.",
    ),
    ArchiveSurveySpec(
        name="HATNet",
        bright_saturation_mag=8.5,
        faint_limit_mag=13.5,
        typical_precision_ppm=5000.0,
        suitable_for_planet_exclusion=True,
        notes="Northern bright-star transit survey.",
    ),
    ArchiveSurveySpec(
        name="NGTS",
        bright_saturation_mag=9.0,
        faint_limit_mag=15.0,
        typical_precision_ppm=1500.0,
        suitable_for_planet_exclusion=True,
        notes="High-precision southern ground survey; strong for long-period follow-up.",
    ),
    ArchiveSurveySpec(
        name="Kepler_K2",
        bright_saturation_mag=7.0,
        faint_limit_mag=16.5,
        typical_precision_ppm=100.0,
        suitable_for_planet_exclusion=True,
        notes="Ultra-high precision for overlapping fields.",
    ),
    ArchiveSurveySpec(
        name="ASAS-SN",
        bright_saturation_mag=11.0,
        faint_limit_mag=17.0,
        typical_precision_ppm=15000.0,
        suitable_for_planet_exclusion=False,
        notes="Saturates at V~10-11; ~1-2% precision, mainly catches deep EBs.",
    ),
    ArchiveSurveySpec(
        name="ZTF",
        bright_saturation_mag=13.0,
        faint_limit_mag=20.5,
        typical_precision_ppm=10000.0,
        suitable_for_planet_exclusion=True,
        notes="Saturates at m~12.5-13.5; valuable for faint M dwarfs only.",
    ),
    ArchiveSurveySpec(
        name="DASCH_DR7",
        bright_saturation_mag=5.0,
        faint_limit_mag=14.0,
        typical_precision_ppm=150000.0,
        suitable_for_planet_exclusion=False,
        notes="~0.1-0.2 mag precision over 100 yr; deep (>20-30%) EBs & variability only.",
    ),
)


class SkyBoTMatch(BaseModel):
    """A known Solar System object near the target aperture or background annulus."""

    name: str
    object_class: str
    ra_deg: float
    dec_deg: float
    separation_arcsec: float
    vmag: float | None = None
    in_background_annulus: bool = False


class NoveltyReport(BaseModel):
    """Aggregated novelty and known-impostor cross-check for a candidate."""

    tic_id: int
    status: str  # "NOVEL" | "KNOWN_PLANET" | "KNOWN_TOI" | "KNOWN_EB_OR_VAR"
    confirmed_planets: list[dict[str, Any]] = Field(default_factory=list)
    tois: list[dict[str, Any]] = Field(default_factory=list)
    known_ebs_or_vars: list[dict[str, Any]] = Field(default_factory=list)
    literature_bibcodes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def recommended_archives_for_target(
    target_mag: float,
    observed_depth_ppm: float,
    min_detection_snr: float = 5.0,
) -> list[ArchiveSurveySpec]:
    """Return archival surveys unsaturated at `target_mag` and sensitive to `observed_depth_ppm`."""
    selected: list[ArchiveSurveySpec] = []
    for survey in ARCHIVAL_SURVEYS:
        if not (survey.bright_saturation_mag <= target_mag <= survey.faint_limit_mag):
            continue
        # Only mark useful if a single transit of depth `observed_depth_ppm` could
        # plausibly reach min_detection_snr across ~several points, or for deep EBs.
        if survey.suitable_for_planet_exclusion or observed_depth_ppm >= (
            survey.typical_precision_ppm * min_detection_snr / 2.0
        ):
            selected.append(survey)
    return selected


class ArchiveClient:
    """HTTP client for NASA Exoplanet Archive, SIMBAD, VizieR, SkyBoT, and SciX."""

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        scix_api_token: str = "",
        timeout_sec: float = 45.0,
        max_concurrent_requests: int = 4,
    ) -> None:
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout_sec)
        self._scix_token = scix_api_token
        self._lock = threading.RLock()
        self._semaphore = threading.Semaphore(max(1, int(max_concurrent_requests)))
        self._failed_simbad_urls: set[str] = set()
        self._vizier_tap_unreachable: bool = False
        self._confirmed_planets_cache: dict[int, list[dict[str, Any]]] = {}
        self._tois_cache: dict[int, list[dict[str, Any]]] = {}
        self._exofop_ctois_cache: dict[int, list[dict[str, Any]]] = {}
        self._vizier_cache: dict[tuple[str, float, float, float, int], list[dict[str, Any]]] = {}

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> ArchiveClient:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def query_nasa_exoplanet_archive(self, adql: str) -> list[dict[str, Any]]:
        """Run a synchronous TAP ADQL query against the NASA Exoplanet Archive."""
        with self._semaphore:
            resp = self._http.get(
                NASA_EXOPLANET_TAP_URL,
                params={"query": adql, "format": "json"},
            )
            resp.raise_for_status()
            return list(resp.json())

    def query_confirmed_planets_by_tic(self, tic_id: int) -> list[dict[str, Any]]:
        key = int(tic_id)
        with self._lock:
            if key in self._confirmed_planets_cache:
                return [dict(r) for r in self._confirmed_planets_cache[key]]
        adql = (
            "SELECT pl_name, hostname, ra, dec, pl_orbper, pl_tranmid, pl_rade, "
            "pl_bmassj, pl_orbeccen, tic_id "
            f"FROM pscomppars WHERE tic_id = 'TIC {key}'"
        )
        rows = self.query_nasa_exoplanet_archive(adql)
        with self._lock:
            self._confirmed_planets_cache[key] = [dict(r) for r in rows]
        return rows

    def query_tois_by_tic(self, tic_id: int) -> list[dict[str, Any]]:
        key = int(tic_id)
        with self._lock:
            if key in self._tois_cache:
                return [dict(r) for r in self._tois_cache[key]]
        adql = (
            "SELECT toi, tid, tfopwg_disp, pl_orbper, pl_tranmid, pl_trandurh, "
            "pl_trandep, pl_rade "
            f"FROM toi WHERE tid = {key}"
        )
        rows = self.query_nasa_exoplanet_archive(adql)
        with self._lock:
            self._tois_cache[key] = [dict(r) for r in rows]
        return rows

    def query_simbad_otypes(
        self, ra_deg: float, dec_deg: float, radius_arcsec: float = 15.0
    ) -> list[dict[str, Any]]:
        """Query SIMBAD TAP (CDS primary, CfA Harvard mirror fallback) for otypes."""
        radius_deg = radius_arcsec / 3600.0
        adql = (
            "SELECT main_id, otype, ra, dec FROM basic "
            "WHERE CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {ra_deg:.7f}, {dec_deg:.7f}, {radius_deg:.6f})) = 1"
        )
        last_exc: Exception | None = None
        for url in SIMBAD_TAP_URLS:
            with self._lock:
                if url in self._failed_simbad_urls:
                    continue
            try:
                with self._semaphore:
                    resp = self._http.post(
                        url,
                        data={
                            "REQUEST": "doQuery",
                            "LANG": "ADQL",
                            "FORMAT": "json",
                            "QUERY": adql,
                        },
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                cols = [c["name"] for c in payload.get("metadata", [])]
                return [dict(zip(cols, row)) for row in payload.get("data", [])]
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code == 404:
                    with self._lock:
                        self._failed_simbad_urls.add(url)
                logging.warning("SIMBAD TAP query failed on %s: %s", url, exc)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
                last_exc = exc
                with self._lock:
                    self._failed_simbad_urls.add(url)
                logging.warning("SIMBAD TAP transport error on %s: %s", url, exc)
            except Exception as exc:  # pylint: disable=broad-except
                last_exc = exc
                logging.warning("SIMBAD TAP query failed on %s: %s", url, exc)
        if last_exc is None:
            raise RuntimeError("All SIMBAD TAP endpoints previously failed in this session.")
        raise last_exc

    def query_skybot_asteroids(
        self,
        ra_deg: float,
        dec_deg: float,
        epoch_jd: float,
        aperture_radius_arcsec: float = 60.0,
        background_annulus_arcsec: float = 180.0,
    ) -> list[SkyBoTMatch]:
        """Query IMCCE SkyBoT for Solar System objects in aperture or background annulus."""
        with self._semaphore:
            resp = self._http.get(
                SKYBOT_CONE_URL,
                params={
                    "-ep": f"{epoch_jd:.6f}",
                    "-ra": f"{ra_deg:.6f}",
                    "-dec": f"{dec_deg:.6f}",
                    "-rs": f"{background_annulus_arcsec:.1f}",
                    "-mime": "text",
                    "-output": "basic",
                    "-loc": "500",
                },
            )
            resp.raise_for_status()
            text = resp.text
        return parse_skybot_text(text, aperture_radius_arcsec=aperture_radius_arcsec)

    def query_scix_bibcodes(self, query_str: str, rows: int = 10) -> list[str]:
        """Query NASA SciX / ADS for literature bibcodes (requires optional token)."""
        if not self._scix_token:
            return []
        with self._semaphore:
            resp = self._http.get(
                SCIX_SEARCH_URL,
                headers={"Authorization": f"Bearer {self._scix_token}"},
                params={"q": query_str, "fl": "bibcode", "rows": rows},
            )
            resp.raise_for_status()
            docs = resp.json().get("response", {}).get("docs", [])
        return [str(d["bibcode"]) for d in docs if "bibcode" in d]

    def query_vizier_cone(
        self,
        catalog_id: str,
        ra_deg: float,
        dec_deg: float,
        radius_arcsec: float = 15.0,
        max_rows: int = 100,
    ) -> list[dict[str, Any]]:
        """Execute an ADQL cone query against VizieR TAP for `catalog_id`."""
        v_key = (
            str(catalog_id),
            round(float(ra_deg), 4),
            round(float(dec_deg), 4),
            round(float(radius_arcsec), 1),
            int(max_rows),
        )
        with self._lock:
            if v_key in self._vizier_cache:
                return [dict(r) for r in self._vizier_cache[v_key]]
        radius_deg = radius_arcsec / 3600.0
        coord_pairs = (
            ("RA_ICRS", "DE_ICRS")
            if catalog_id.startswith("I/358")
            else ("RAJ2000", "DEJ2000")
        )
        candidates = (coord_pairs, ("RA_ICRS", "DE_ICRS"), ("_RAJ2000", "_DEJ2000"))
        last_exc: Exception | None = None
        seen: set[tuple[str, str]] = set()
        for ra_col, dec_col in candidates:
            if (ra_col, dec_col) in seen:
                continue
            seen.add((ra_col, dec_col))
            adql = (
                f'SELECT TOP {int(max_rows)} * FROM "{catalog_id}" '
                f"WHERE 1=CONTAINS(POINT('ICRS', {ra_col}, {dec_col}), "
                f"CIRCLE('ICRS', {ra_deg:.7f}, {dec_deg:.7f}, {radius_deg:.6f}))"
            )
            with self._lock:
                if self._vizier_tap_unreachable:
                    break
            caller_read_t = getattr(self._http.timeout, "read", None)
            tap_timeout = min(float(caller_read_t), 6.0) if caller_read_t is not None else 6.0
            try:
                with self._semaphore:
                    resp = self._http.post(
                        VIZIER_TAP_URL,
                        data={
                            "REQUEST": "doQuery",
                            "LANG": "ADQL",
                            "FORMAT": "json",
                            "QUERY": adql,
                        },
                        timeout=tap_timeout,
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                cols = [c["name"] for c in payload.get("metadata", [])]
                rows = [dict(zip(cols, row)) for row in payload.get("data", [])]
                with self._lock:
                    self._vizier_cache[v_key] = [dict(r) for r in rows]
                return rows
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code in (400, 404):
                    continue
                break
            except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
                last_exc = exc
                with self._lock:
                    self._vizier_tap_unreachable = True
                logging.warning("VizieR TAP failed on %s (%s): %s (switching to ASU fallback)", catalog_id, ra_col, exc)
                break
            except Exception as exc:  # pylint: disable=broad-except
                last_exc = exc
                logging.warning("VizieR TAP failed on %s (%s): %s", catalog_id, ra_col, exc)
                break

        # Fallback: VizieR Harvard ASU TSV cone search (handles CDS TAP outages).
        try:
            with self._semaphore:
                resp = self._http.get(
                    VIZIER_ASU_FALLBACK_URL,
                    params={
                        "-source": catalog_id,
                        "-c": f"{ra_deg:.7f} {dec_deg:+.7f}",
                        "-c.rs": f"{radius_arcsec:.2f}",
                        "-out.max": str(int(max_rows)),
                    },
                )
                resp.raise_for_status()
                rows = _parse_vizier_asu_tsv(resp.text)
            with self._lock:
                self._vizier_cache[v_key] = [dict(r) for r in rows]
            return rows
        except Exception as exc:  # pylint: disable=broad-except
            if last_exc is not None:
                raise last_exc from exc
            raise

    def query_exofop_ctois(self, tic_id: int) -> list[dict[str, Any]]:
        """Query ExoFOP-TESS target JSON endpoint for Community TOIs (CTOIs)."""
        key = int(tic_id)
        with self._lock:
            if key in self._exofop_ctois_cache:
                return [dict(r) for r in self._exofop_ctois_cache[key]]
        with self._semaphore:
            resp = self._http.get(
                EXOFOP_TARGET_URL,
                params={"id": str(key), "json": "1"},
            )
            resp.raise_for_status()
            payload = resp.json()
        ctois = payload.get("ctois") or []
        rows = [dict(row) for row in ctois if isinstance(row, dict)]
        with self._lock:
            self._exofop_ctois_cache[key] = [dict(r) for r in rows]
        return rows

    def query_all_exofop_ctoi_tics(self) -> set[int]:
        """Bulk-download all ExoFOP-TESS Community TOI (CTOI) TIC IDs in a single request."""
        with self._semaphore:
            resp = self._http.get(
                EXOFOP_CTOI_DOWNLOAD_URL,
                params={"sort": "ctoi", "output": "csv"},
            )
            resp.raise_for_status()
            text = resp.text
        tics: set[int] = set()
        for row in _parse_csv_rows(text):
            raw = row.get("tic id") or row.get("tic") or row.get("tid")
            if raw in (None, ""):
                continue
            try:
                tid = int(str(raw).strip())
            except (TypeError, ValueError):
                continue
            if tid > 0:
                tics.add(tid)
        return tics

    def query_binnenfeld26_matches(
        self,
        tic_id: int | None = None,
        source_id: int | None = None,
        ra_deg: float | None = None,
        dec_deg: float | None = None,
        radius_arcsec: float = 15.0,
        local_table: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Check Binnenfeld et al. (2026, arXiv:2612.03385) Gaia DR4 x TESS matches."""
        matches: list[dict[str, Any]] = []
        if local_table:
            for row in local_table:
                if tic_id is not None and row.get("tic_id") is not None:
                    if int(row["tic_id"]) == int(tic_id):
                        matches.append(dict(row))
                        continue
                if source_id is not None:
                    sid_val = row.get("source_id") or row.get("gaia_dr4_source_id")
                    if sid_val is not None and int(sid_val) == int(source_id):
                        matches.append(dict(row))
                        continue
                if (
                    ra_deg is not None
                    and dec_deg is not None
                    and row.get("ra_deg") is not None
                    and row.get("dec_deg") is not None
                ):
                    cos_d = max(math.cos(math.radians(dec_deg)), 1e-6)
                    d_ra = (float(row["ra_deg"]) - ra_deg) * cos_d * 3600.0
                    d_dec = (float(row["dec_deg"]) - dec_deg) * 3600.0
                    if math.hypot(d_ra, d_dec) <= radius_arcsec:
                        matches.append(dict(row))
            if matches:
                return matches

        cat_id = VIZIER_CATALOGS.get("binnenfeld2026")
        if cat_id and ra_deg is not None and dec_deg is not None:
            try:
                return self.query_vizier_cone(
                    cat_id, ra_deg=ra_deg, dec_deg=dec_deg, radius_arcsec=radius_arcsec
                )
            except Exception as exc:  # pylint: disable=broad-except
                logging.debug("Binnenfeld26 VizieR lookup unavailable: %s", exc)
        return matches

    def fetch_archival_lightcurve(
        self,
        survey_name: str,
        ra_deg: float,
        dec_deg: float,
        tic_id: int | None = None,
        target_mag: float | None = None,
        radius_arcsec: float = 5.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fetch archival photometry as `(time_btjd, flux, flux_err)` with saturation check."""
        empty = (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )
        norm_name = survey_name.strip().lower().replace("-", "_").replace("/", "_")
        spec = next(
            (
                s
                for s in ARCHIVAL_SURVEYS
                if s.name.lower().replace("-", "_").replace("/", "_") == norm_name
            ),
            None,
        )
        if spec is not None and target_mag is not None:
            if target_mag < spec.bright_saturation_mag:
                logging.info(
                    "Skipping %s archival light curve: target mag %.2f brighter than saturation %.2f.",
                    spec.name,
                    target_mag,
                    spec.bright_saturation_mag,
                )
                return empty
            if target_mag > spec.faint_limit_mag:
                logging.info(
                    "Skipping %s archival light curve: target mag %.2f fainter than limit %.2f.",
                    spec.name,
                    target_mag,
                    spec.faint_limit_mag,
                )
                return empty

        rows: list[dict[str, Any]] = []
        if norm_name == "ztf":
            with self._semaphore:
                resp = self._http.get(
                    ZTF_LIGHTCURVE_URL,
                    params={
                        "POS": f"CIRCLE {ra_deg:.6f} {dec_deg:.6f} {radius_arcsec / 3600.0:.6f}",
                        "FORMAT": "CSV",
                    },
                )
                resp.raise_for_status()
                text = resp.text
            rows = _parse_csv_rows(text)
        elif norm_name in ("superwasp", "kelt", "hatnet"):
            table_map = {
                "superwasp": "superwasp_ts",
                "kelt": "kelt_ts",
                "hatnet": "hatnet_ts",
            }
            table = table_map[norm_name]
            adql = (
                f"SELECT * FROM {table} WHERE 1=CONTAINS("
                f"POINT('ICRS', ra, dec), "
                f"CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_arcsec / 3600.0:.6f}))"
            )
            rows = self.query_nasa_exoplanet_archive(adql)
        elif norm_name == "ngts":
            adql = (
                "SELECT TOP 5000 * FROM ngts.photometry WHERE 1=CONTAINS("
                f"POINT('ICRS', s_ra, s_dec), "
                f"CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_arcsec / 3600.0:.6f}))"
            )
            with self._semaphore:
                resp = self._http.post(
                    ESO_TAP_URL,
                    data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
                )
                resp.raise_for_status()
                payload = resp.json()
            cols = [c["name"] for c in payload.get("metadata", [])]
            rows = [dict(zip(cols, r)) for r in payload.get("data", [])]
        elif norm_name in ("asas_sn", "asassn"):
            with self._semaphore:
                resp = self._http.get(
                    ASASSN_SKYPATROL_URL,
                    params={"ra": f"{ra_deg:.6f}", "dec": f"{dec_deg:.6f}", "format": "json"},
                )
                resp.raise_for_status()
                data = resp.json()
            rows = data if isinstance(data, list) else data.get("data", [])
        elif norm_name in ("dasch_dr7", "dasch"):
            with self._semaphore:
                resp = self._http.get(
                    DASCH_API_URL,
                    params={"ra": f"{ra_deg:.6f}", "dec": f"{dec_deg:.6f}", "radius": f"{radius_arcsec:.1f}"},
                )
                resp.raise_for_status()
                data = resp.json()
            rows = data if isinstance(data, list) else data.get("data", [])
        else:
            raise ValueError(f"Unsupported archival light-curve survey: {survey_name}")

        return _rows_to_normalized_lightcurve(rows)

    def check_novelty(
        self, tic_id: int, ra_deg: float, dec_deg: float
    ) -> NoveltyReport:
        """Aggregate confirmed-planet, TOI, SIMBAD EB/variable, and SciX checks."""
        warnings: list[str] = []
        confirmed: list[dict[str, Any]] = []
        try:
            confirmed = self.query_confirmed_planets_by_tic(tic_id)
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"NASA Exoplanet Archive (pscomppars) unavailable: {exc}")
        tois: list[dict[str, Any]] = []
        try:
            tois = self.query_tois_by_tic(tic_id)
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"NASA Exoplanet Archive (TOI) unavailable: {exc}")
        simbad_rows: list[dict[str, Any]] = []
        try:
            simbad_rows = self.query_simbad_otypes(ra_deg, dec_deg)
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"SIMBAD unavailable: {exc}")

        ebs_or_vars = [
            r
            for r in simbad_rows
            if any(
                tag in str(r.get("otype", ""))
                for tag in ("EB", "SB", "V*", "Puls", "Y*O", "RotV")
            )
        ]
        bibcodes = self.query_scix_bibcodes(f'"TIC {tic_id}"')

        if confirmed:
            status = "KNOWN_PLANET"
        elif tois:
            status = "KNOWN_TOI"
        elif ebs_or_vars:
            status = "KNOWN_EB_OR_VAR"
        else:
            status = "NOVEL"

        return NoveltyReport(
            tic_id=tic_id,
            status=status,
            confirmed_planets=confirmed,
            tois=tois,
            known_ebs_or_vars=ebs_or_vars,
            literature_bibcodes=bibcodes,
            warnings=warnings,
        )


def _parse_skybot_coord(val: str, is_ra_hours: bool) -> float:
    """Parse either decimal degrees or SkyBoT sexagesimal `HH MM SS` / `+DD MM SS`."""
    tokens = val.strip().split()
    if len(tokens) == 1:
        return float(tokens[0])
    if len(tokens) == 3:
        d = float(tokens[0])
        m = float(tokens[1])
        s = float(tokens[2])
        sign = -1.0 if tokens[0].startswith("-") or d < 0.0 else 1.0
        deg = sign * (abs(d) + m / 60.0 + s / 3600.0)
        return deg * 15.0 if is_ra_hours else deg
    raise ValueError(f"Unrecognized coordinate format: {val}")


def parse_skybot_text(
    text: str, aperture_radius_arcsec: float = 60.0
) -> list[SkyBoTMatch]:
    """Parse pipe-delimited IMCCE SkyBoT text response into SkyBoTMatch records."""
    matches: list[SkyBoTMatch] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = [p.strip() for p in stripped.split("|")]
        if len(parts) < 8:
            continue
        try:
            name = parts[1]
            ra_deg = _parse_skybot_coord(parts[2], is_ra_hours=True)
            dec_deg = _parse_skybot_coord(parts[3], is_ra_hours=False)
            obj_class = parts[4]
            vmag = float(parts[5]) if parts[5] not in ("", "nan") else None
            sep_arcsec = float(parts[7])
        except ValueError:
            logging.debug("Skipping unparseable SkyBoT line: %s", stripped)
            continue
        matches.append(
            SkyBoTMatch(
                name=name,
                object_class=obj_class,
                ra_deg=ra_deg,
                dec_deg=dec_deg,
                separation_arcsec=sep_arcsec,
                vmag=vmag,
                in_background_annulus=sep_arcsec > aperture_radius_arcsec,
            )
        )
    return sorted(matches, key=lambda m: m.separation_arcsec)


def _parse_vizier_asu_tsv(tsv_text: str) -> list[dict[str, Any]]:
    """Parse VizieR `asu-tsv` response (skipping `#` comments and unit/separator lines)."""
    data_lines = [
        ln for ln in tsv_text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if len(data_lines) < 4:
        return []
    headers = [h.strip() for h in data_lines[0].split("\t")]
    # Line 1 = units, Line 2 = dashes ('---'), Lines 3+ = data rows
    rows: list[dict[str, Any]] = []
    for ln in data_lines[3:]:
        if set(ln.replace("\t", "").strip()) <= {"-"}:
            continue
        vals = [v.strip() for v in ln.split("\t")]
        row: dict[str, Any] = {}
        for h, v in zip(headers, vals):
            if v == "":
                row[h] = None
            else:
                try:
                    row[h] = int(v) if v.isdigit() else float(v)
                except ValueError:
                    row[h] = v
        rows.append(row)
    return rows


def _parse_csv_rows(csv_text: str) -> list[dict[str, Any]]:
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    return [
        {str(k).strip().lower(): v for k, v in row.items() if k is not None}
        for row in reader
    ]


def _pick_row_float(row: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    lower_row = {str(k).lower(): v for k, v in row.items()}
    for key in keys:
        if key in lower_row and lower_row[key] not in (None, "", "nan", "NaN", "null"):
            try:
                val = float(lower_row[key])
                if math.isfinite(val):
                    return val
            except (TypeError, ValueError):
                continue
    return None


def _rows_to_normalized_lightcurve(
    rows: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times: list[float] = []
    fluxes: list[float] = []
    errs: list[float] = []
    is_mag = False

    for row in rows:
        t_btjd = _pick_row_float(row, ("t_btjd", "btjd"))
        if t_btjd is None:
            jd = _pick_row_float(row, ("hjd", "bjd", "jd", "tmid", "time_jd"))
            if jd is not None:
                t_btjd = jd - BTJD_OFFSET if jd > 2_400_000.0 else jd + 2_400_000.0 - BTJD_OFFSET
            else:
                mjd = _pick_row_float(row, ("mjd", "hmjd", "t_mjd"))
                if mjd is not None:
                    t_btjd = (mjd + 2_400_000.5) - BTJD_OFFSET
        if t_btjd is None:
            continue

        flux = _pick_row_float(row, ("flux", "rel_flux", "tamflux2", "flux_norm"))
        ferr = _pick_row_float(row, ("flux_err", "rel_flux_err", "flux_error", "err"))
        if flux is not None:
            times.append(t_btjd)
            fluxes.append(flux)
            errs.append(ferr if ferr is not None and ferr > 0.0 else 0.005 * abs(flux))
            continue

        mag = _pick_row_float(row, ("mag", "vmag", "tmag", "gmag", "mag_autocorr"))
        merr = _pick_row_float(row, ("magerr", "mag_err", "e_mag", "err"))
        if mag is not None:
            is_mag = True
            times.append(t_btjd)
            fluxes.append(mag)
            errs.append(merr if merr is not None and merr > 0.0 else 0.01)

    if not times:
        empty = np.array([], dtype=float)
        return empty, empty.copy(), empty.copy()

    t_arr = np.asarray(times, dtype=float)
    f_arr = np.asarray(fluxes, dtype=float)
    e_arr = np.asarray(errs, dtype=float)
    order = np.argsort(t_arr)
    t_arr, f_arr, e_arr = t_arr[order], f_arr[order], e_arr[order]

    if is_mag:
        med_mag = float(np.median(f_arr))
        rel_flux = 10.0 ** (-0.4 * (f_arr - med_mag))
        rel_err = rel_flux * (0.4 * math.log(10.0)) * e_arr
        return t_arr, rel_flux, rel_err

    med_flux = float(np.median(f_arr))
    if med_flux > 0.0:
        return t_arr, f_arr / med_flux, e_arr / med_flux
    return t_arr, f_arr, e_arr
