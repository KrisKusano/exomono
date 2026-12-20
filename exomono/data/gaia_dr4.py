"""ESA Gaia DR4 TAP, live schema introspection, and DataLink client.

Supports:
- Runtime `tap_schema.tables` / `tap_schema.columns` introspection with Tier-1
  local caching (never hardcoding volatile Dec-2026 DR4 column names blindly).
- Explicit Gaia TCB -> BJD_TDB -> TESS BTJD epoch conversion via Astropy.
- Covariance matrix unpacking from Gaia `corr_vec` + `bit_index`.
- Adaptive neighbor-cone queries (>= 2.5'-3.5') with proper-motion propagation
  to the TESS observation epoch for blend-budget vetting.
- DataLink product discovery/retrieval (`epoch_astrometry`, `epoch_photometry`,
  `epoch_rv`).
"""

from __future__ import annotations

import csv
import io
import json
import math
import threading
import time
from typing import Any, Literal
import xml.etree.ElementTree as ET

from absl import logging
from astropy.coordinates import angular_separation
from astropy.table import Table
from astropy.time import Time
import httpx
import numpy as np
from pydantic import BaseModel, Field

from exomono.constants import BTJD_OFFSET
from exomono.storage.cache_manager import CacheTier, TieredCacheManager

GAIA_TAP_SYNC_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_DATALINK_URL = "https://gea.esac.esa.int/data-server/datalink/links"
MAST_INVOKE_URL = "https://mast.stsci.edu/api/v0/invoke"

# Gaia DR3/DR4 epoch-table time origin: BJD_TCB - 2455197.5 (J2010.0).
GAIA_EPOCH_J2010_JD = 2455197.5

# Reference epochs (in Julian years, TCB): DR3 = J2016.0, DR4 = J2017.5.
GAIA_DR4_REF_EPOCH_JYEAR = 2017.5

DEFAULT_DR4_TABLES = (
    "gaiadr4.gaia_source",
    "gaiadr4.gaia_exoplanet_candidates",
    "gaiadr4.nss_two_body_orbit",
    "gaiadr4.nss_acceleration_astro_supp",
)


class ColumnSchema(BaseModel):
    """Metadata for a single column returned by `tap_schema.columns`."""

    column_name: str
    datatype: str | None = None
    unit: str | None = None
    description: str | None = None


class TableSchema(BaseModel):
    """Cached TAP schema for a Gaia DR4 table."""

    table_name: str
    columns: list[ColumnSchema] = Field(default_factory=list)

    def has_column(self, name: str) -> bool:
        return any(c.column_name == name for c in self.columns)

    def column_names(self) -> list[str]:
        return [c.column_name for c in self.columns]


class GaiaNeighbor(BaseModel):
    """A Gaia DR4 star inside the TESS blend-budget cone around a target."""

    source_id: int
    ra_deg_at_epoch: float
    dec_deg_at_epoch: float
    separation_arcsec: float
    phot_g_mean_mag: float | None = None
    delta_g_mag: float | None = None
    flux_ratio_to_target: float | None = None
    ruwe: float | None = None
    parallax_mas: float | None = None


class DataLinkProduct(BaseModel):
    """Metadata pointer returned by the ESA Gaia DataLink service."""

    semantics: str
    access_url: str
    content_type: str | None = None
    description: str | None = None


class GaiaEpochAstrometry(BaseModel):
    """Parsed Gaia DR4 epoch astrometry time series."""

    source_id: int | None = None
    t_jyear: list[float] = Field(default_factory=list)
    t_btjd: list[float] = Field(default_factory=list)
    scan_angle_psi_rad: list[float] = Field(default_factory=list)
    al_pos_mas: list[float] = Field(default_factory=list)
    al_err_mas: list[float] = Field(default_factory=list)
    parallax_factor_al: list[float] = Field(default_factory=list)


class GaiaEpochRV(BaseModel):
    """Parsed Gaia DR4 epoch radial-velocity time series."""

    source_id: int | None = None
    t_jyear: list[float] = Field(default_factory=list)
    t_btjd: list[float] = Field(default_factory=list)
    rv_kms: list[float] = Field(default_factory=list)
    rv_err_kms: list[float] = Field(default_factory=list)


class GaiaEpochPhotometry(BaseModel):
    """Parsed Gaia DR4 epoch photometry time series."""

    source_id: int | None = None
    band: str = "G"
    t_jyear: list[float] = Field(default_factory=list)
    t_btjd: list[float] = Field(default_factory=list)
    g_mag: list[float] = Field(default_factory=list)
    g_flux: list[float] = Field(default_factory=list)
    g_flux_err: list[float] = Field(default_factory=list)


def gaia_tcb_days_to_btjd(
    t_days_since_ref: float,
    ref_epoch_jyear: float = GAIA_DR4_REF_EPOCH_JYEAR,
) -> float:
    """Convert Gaia TCB days-since-reference-epoch to TESS BTJD (BJD_TDB - 2457000).

    Explicitly performs the TCB -> TDB relativistic time-scale conversion via
    `astropy.time.Time` so timing offsets (~tens of seconds) are accounted for.
    """
    ref_tcb = Time(ref_epoch_jyear, format="jyear", scale="tcb")
    epoch_tcb = Time(ref_tcb.jd + t_days_since_ref, format="jd", scale="tcb")
    return float(epoch_tcb.tdb.jd - BTJD_OFFSET)


def adaptive_blend_delta_mag(
    observed_depth_ppm: float,
    max_eb_depth: float = 1.0,
    safety_margin_mag: float = 0.5,
) -> float:
    """Compute faintest neighbor Δm capable of causing an observed transit depth.

    A neighbor Δm fainter than the target can mimic an observed depth δ only if:
        Δm <= 2.5 * log10(δ_EB,max / δ)
    Adding `safety_margin_mag` accounts for photometric uncertainty and T-vs-G
    bandpass color differences.
    """
    if observed_depth_ppm <= 0:
        raise ValueError("observed_depth_ppm must be positive.")
    depth_frac = observed_depth_ppm * 1e-6
    if depth_frac >= max_eb_depth:
        return safety_margin_mag
    return float(2.5 * math.log10(max_eb_depth / depth_frac) + safety_margin_mag)


def unpack_gaia_corr_matrix(
    errors: np.ndarray,
    corr_vec: np.ndarray,
    bit_index: int | None = None,
) -> np.ndarray:
    """Reconstruct a full symmetric covariance matrix from Gaia `corr_vec`.

    Gaia NSS tables pack the strict lower triangle (row-major: (1,0), (2,0),
    (2,1), (3,0), ...) of the correlation matrix into `corr_vec`. If `bit_index`
    is provided, only active parameter indices (set bits) are populated.
    """
    errs = np.asarray(errors, dtype=float)
    n = errs.size
    if bit_index is not None:
        active = [i for i in range(n) if (bit_index >> i) & 1]
    else:
        active = list(range(n))

    m = len(active)
    expected_len = m * (m - 1) // 2
    corr_arr = np.asarray(corr_vec, dtype=float)
    if corr_arr.size != expected_len:
        raise ValueError(
            f"corr_vec length {corr_arr.size} does not match expected "
            f"{expected_len} for {m} active parameters."
        )

    corr = np.eye(n, dtype=float)
    idx = 0
    for row_pos in range(1, m):
        for col_pos in range(row_pos):
            i = active[row_pos]
            j = active[col_pos]
            val = float(corr_arr[idx])
            corr[i, j] = val
            corr[j, i] = val
            idx += 1

    return corr * np.outer(errs, errs)


def propagate_position_deg(
    ra_deg: float,
    dec_deg: float,
    pmra_mas_yr: float | None,
    pmdec_mas_yr: float | None,
    from_epoch_jyear: float,
    to_epoch_jyear: float,
) -> tuple[float, float]:
    """Linearly propagate (RA, Dec) using Gaia proper motions (pmra includes cos dec)."""
    dt_yr = to_epoch_jyear - from_epoch_jyear
    if dt_yr == 0.0:
        return ra_deg, dec_deg
    pm_ra = pmra_mas_yr or 0.0
    pm_dec = pmdec_mas_yr or 0.0
    cos_dec = max(math.cos(math.radians(dec_deg)), 1e-6)
    new_ra = (ra_deg + (pm_ra * dt_yr / 3_600_000.0) / cos_dec) % 360.0
    new_dec = max(-90.0, min(90.0, dec_deg + (pm_dec * dt_yr / 3_600_000.0)))
    return new_ra, new_dec


def angular_separation_arcsec(
    ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float
) -> float:
    """Angular separation between two sky positions in arcseconds via Astropy."""
    sep_rad = angular_separation(
        math.radians(ra1_deg),
        math.radians(dec1_deg),
        math.radians(ra2_deg),
        math.radians(dec2_deg),
    )
    return float(math.degrees(sep_rad) * 3600.0)


class GaiaDR4Client:
    """Typed client for ESA Gaia DR4 TAP queries and DataLink downloads."""

    def __init__(
        self,
        cache: TieredCacheManager | None = None,
        http_client: httpx.Client | None = None,
        tap_url: str = GAIA_TAP_SYNC_URL,
        datalink_url: str = GAIA_DATALINK_URL,
        timeout_sec: float = 60.0,
        datalink_timeout_sec: float = 5.0,
        datalink_download_timeout_sec: float = 12.0,
        datalink_cooldown_sec: float = 180.0,
        max_concurrent_requests: int = 4,
        datalink_error_threshold: int = 3,
    ) -> None:
        self._cache = cache
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout_sec)
        self._tap_url = tap_url
        self._datalink_url = datalink_url
        self._datalink_timeout_sec = min(float(timeout_sec), float(datalink_timeout_sec))
        self._datalink_download_timeout_sec = min(
            float(timeout_sec), max(float(datalink_download_timeout_sec), self._datalink_timeout_sec)
        )
        self._datalink_cooldown_sec = max(0.0, float(datalink_cooldown_sec))
        self._lock = threading.RLock()
        self._semaphore = threading.Semaphore(max(1, int(max_concurrent_requests)))
        self._datalink_links_cache: dict[tuple[str, int], list[DataLinkProduct]] = {}
        self._datalink_consecutive_errors: int = 0
        self._datalink_disabled_until: float = 0.0
        self._datalink_last_error: str | None = None
        self._datalink_error_threshold: int = max(1, int(datalink_error_threshold))

    @property
    def datalink_circuit_open(self) -> bool:
        """True while the DataLink transport circuit-breaker is in cooldown."""
        with self._lock:
            return time.monotonic() < self._datalink_disabled_until

    @property
    def last_datalink_error(self) -> str | None:
        """Last transport error observed on Gaia DataLink, if any."""
        with self._lock:
            return self._datalink_last_error

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> GaiaDR4Client:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def query_adql(self, adql: str) -> list[dict[str, Any]]:
        """Execute a synchronous ADQL query and return rows as dicts."""
        with self._semaphore:
            resp = self._http.post(
                self._tap_url,
                data={
                    "REQUEST": "doQuery",
                    "LANG": "ADQL",
                    "FORMAT": "json",
                    "QUERY": adql,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
        col_names = [col["name"] for col in payload.get("metadata", [])]
        rows = payload.get("data", [])
        return [dict(zip(col_names, row)) for row in rows]

    def list_dr4_tables(self, use_cache: bool = True) -> list[str]:
        """Discover available tables in the `gaiadr4` TAP schema."""
        cache_key = "gaia_dr4_table_list"
        if use_cache and self._cache is not None:
            cached = self._cache.get_path(cache_key)
            if cached is not None:
                return json.loads(cached.read_text(encoding="utf-8"))

        rows = self.query_adql(
            "SELECT table_name FROM tap_schema.tables "
            "WHERE schema_name = 'gaiadr4' ORDER BY table_name"
        )
        tables = [str(r["table_name"]) for r in rows]
        if self._cache is not None:
            self._cache.put_bytes(
                cache_key,
                "gaia_dr4_tables.json",
                json.dumps(tables, indent=2).encode("utf-8"),
                tier=CacheTier.TIER1_PINNED,
            )
        return tables

    def introspect_table_schema(
        self, table_name: str, use_cache: bool = True
    ) -> TableSchema:
        """Fetch and Tier-1-cache the live column schema of a Gaia TAP table."""
        safe_name = table_name.replace(".", "_")
        cache_key = f"gaia_schema_{safe_name}"
        if use_cache and self._cache is not None:
            cached = self._cache.get_path(cache_key)
            if cached is not None:
                return TableSchema.model_validate_json(
                    cached.read_text(encoding="utf-8")
                )

        adql = (
            "SELECT column_name, datatype, unit, description "
            "FROM tap_schema.columns "
            f"WHERE table_name = '{table_name}' "
            "ORDER BY column_index"
        )
        rows = self.query_adql(adql)
        schema = TableSchema(
            table_name=table_name,
            columns=[
                ColumnSchema(
                    column_name=str(r["column_name"]),
                    datatype=r.get("datatype"),
                    unit=r.get("unit"),
                    description=r.get("description"),
                )
                for r in rows
            ],
        )
        if self._cache is not None:
            self._cache.put_bytes(
                cache_key,
                f"schemas/{safe_name}.json",
                schema.model_dump_json(indent=2).encode("utf-8"),
                tier=CacheTier.TIER1_PINNED,
            )
        return schema

    def query_neighbors(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_arcsec: float = 150.0,
        target_gmag: float | None = None,
        max_delta_mag: float | None = None,
        obs_epoch_jyear: float = 2020.0,
        ref_epoch_jyear: float = GAIA_DR4_REF_EPOCH_JYEAR,
        source_table: str = "gaiadr4.gaia_source",
    ) -> list[GaiaNeighbor]:
        """Query Gaia sources within `radius_arcsec` and propagate to `obs_epoch_jyear`."""
        radius_deg = radius_arcsec / 3600.0
        mag_filter = ""
        if target_gmag is not None and max_delta_mag is not None:
            mag_limit = target_gmag + max_delta_mag
            mag_filter = f" AND phot_g_mean_mag <= {mag_limit:.3f}"

        adql = (
            "SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, "
            "ruwe, parallax "
            f"FROM {source_table} "
            "WHERE 1=CONTAINS("
            "POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.6f}))"
            f"{mag_filter}"
        )
        rows = self.query_adql(adql)
        neighbors: list[GaiaNeighbor] = []
        for r in rows:
            prop_ra, prop_dec = propagate_position_deg(
                float(r["ra"]),
                float(r["dec"]),
                r.get("pmra"),
                r.get("pmdec"),
                from_epoch_jyear=ref_epoch_jyear,
                to_epoch_jyear=obs_epoch_jyear,
            )
            sep = angular_separation_arcsec(ra_deg, dec_deg, prop_ra, prop_dec)
            gmag = r.get("phot_g_mean_mag")
            delta_g = None
            flux_ratio = None
            if target_gmag is not None and gmag is not None:
                delta_g = float(gmag) - target_gmag
                flux_ratio = 10.0 ** (-0.4 * delta_g)
            neighbors.append(
                GaiaNeighbor(
                    source_id=int(r["source_id"]),
                    ra_deg_at_epoch=prop_ra,
                    dec_deg_at_epoch=prop_dec,
                    separation_arcsec=sep,
                    phot_g_mean_mag=float(gmag) if gmag is not None else None,
                    delta_g_mag=delta_g,
                    flux_ratio_to_target=flux_ratio,
                    ruwe=float(r["ruwe"]) if r.get("ruwe") is not None else None,
                    parallax_mas=(
                        float(r["parallax"]) if r.get("parallax") is not None else None
                    ),
                )
            )
        neighbors.sort(key=lambda n: n.separation_arcsec)
        return neighbors

    def fetch_datalink_products(
        self,
        source_id: int,
        release: str = "Gaia DR4",
        use_cache: bool = True,
    ) -> list[DataLinkProduct]:
        """Retrieve available DataLink epoch product URLs for a Gaia `source_id`.

        Caches discovered links (including empty results) per `(release, source_id)`
        so requesting multiple epoch product types (`epoch_rv`, `epoch_astrometry`,
        `epoch_photometry`) for the same star only queries ESA DataLink once, and
        trips a session circuit-breaker after consecutive transport timeouts.
        """
        cache_key = (str(release), int(source_id))
        now = time.monotonic()
        with self._lock:
            if use_cache and cache_key in self._datalink_links_cache:
                return list(self._datalink_links_cache[cache_key])
            if now < self._datalink_disabled_until:
                return []

        try:
            with self._semaphore:
                resp = self._http.get(
                    self._datalink_url,
                    params={"ID": f"{release} {source_id}"},
                    timeout=self._datalink_timeout_sec,
                )
                resp.raise_for_status()
                products = parse_datalink_votable(resp.text)
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
            with self._lock:
                self._datalink_consecutive_errors += 1
                self._datalink_last_error = str(exc)
                if self._datalink_consecutive_errors >= self._datalink_error_threshold:
                    was_open = time.monotonic() < self._datalink_disabled_until
                    self._datalink_disabled_until = time.monotonic() + self._datalink_cooldown_sec
                    if not was_open:
                        logging.warning(
                            "Gaia DataLink timed out / failed %d consecutive times (%s); "
                            "pausing DataLink lookups for %.0fs.",
                            self._datalink_consecutive_errors,
                            exc,
                            self._datalink_cooldown_sec,
                        )
            raise

        with self._lock:
            self._datalink_consecutive_errors = 0
            self._datalink_disabled_until = 0.0
            self._datalink_last_error = None
            self._datalink_links_cache[cache_key] = list(products)
        return list(products)

    def fetch_epoch_product(
        self,
        source_id: int,
        product_type: Literal["epoch_astrometry", "epoch_rv", "epoch_photometry"],
        release: str = "Gaia DR4",
        ref_epoch_jyear: float = GAIA_DR4_REF_EPOCH_JYEAR,
        use_cache: bool = True,
    ) -> GaiaEpochAstrometry | GaiaEpochRV | GaiaEpochPhotometry | None:
        """Discover, download, cache, and parse a Gaia DataLink epoch product."""
        safe_rel = release.lower().replace(" ", "_")
        cache_key = f"gaia_{safe_rel}_{product_type}_{source_id}"
        if use_cache and self._cache is not None:
            cached = self._cache.get_path(cache_key)
            if cached is not None:
                return parse_datalink_epoch_table(
                    cached.read_bytes(),
                    product_type=product_type,
                    source_id=source_id,
                    ref_epoch_jyear=ref_epoch_jyear,
                )

        products = self.fetch_datalink_products(source_id=source_id, release=release)
        target_token = product_type.lower()
        upper_token = product_type.upper()
        matched = [
            p
            for p in products
            if target_token in p.semantics.lower()
            or upper_token in p.access_url.upper()
            or target_token in (p.description or "").lower()
        ]
        if not matched:
            logging.info(
                "No %s DataLink product found for %s %d.",
                product_type,
                release,
                source_id,
            )
            return None

        with self._semaphore:
            resp = self._http.get(
                matched[0].access_url, timeout=self._datalink_download_timeout_sec
            )
            resp.raise_for_status()
            raw = resp.content
        if self._cache is not None:
            self._cache.put_bytes(
                cache_key,
                f"datalink/{safe_rel}_{source_id}_{product_type}.dat",
                raw,
                tier=CacheTier.TIER1_PINNED,
            )
        return parse_datalink_epoch_table(
            raw,
            product_type=product_type,
            source_id=source_id,
            ref_epoch_jyear=ref_epoch_jyear,
        )


def _extract_rows_from_table(content: bytes | str) -> list[dict[str, Any]]:
    """Read VOTable XML, FITS, or CSV DataLink payload into normalized lower-key dicts."""
    raw_bytes = content.encode("utf-8") if isinstance(content, str) else content
    stripped = raw_bytes.lstrip()

    # 1. FITS binary/ASCII table
    if stripped.startswith(b"SIMPLE"):
        tbl = Table.read(io.BytesIO(raw_bytes), format="fits")
        return [
            {str(col).lower(): row[col] for col in tbl.colnames}
            for row in tbl
        ]

    # 2. VOTable XML
    if stripped.startswith(b"<") and (b"VOTABLE" in stripped[:1024] or b"TABLEDATA" in stripped):
        try:
            tbl = Table.read(io.BytesIO(raw_bytes), format="votable")
            return [
                {str(col).lower(): row[col] for col in tbl.colnames}
                for row in tbl
            ]
        except Exception:  # pylint: disable=broad-except
            # Lightweight fallback XML parser for simple VOTable mocks
            text = raw_bytes.decode("utf-8", errors="replace")
            root = ET.fromstring(text)
            ns = ""
            if root.tag.startswith("{"):
                ns = root.tag.split("}")[0] + "}"
            fields = [
                f.attrib.get("name", "").lower()
                for f in root.findall(f".//{ns}TABLE/{ns}FIELD")
            ]
            out: list[dict[str, Any]] = []
            for tr in root.findall(f".//{ns}TABLEDATA/{ns}TR"):
                vals = [(td.text or "").strip() for td in tr.findall(f"{ns}TD")]
                out.append(dict(zip(fields, vals)))
            return out

    # 3. CSV / TSV text
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return []
    delim = "\t" if "\t" in lines[0] and "," not in lines[0] else ","
    reader = csv.DictReader(lines, delimiter=delim)
    return [
        {str(k).strip().lower(): v for k, v in row.items() if k is not None}
        for row in reader
    ]


def _pick_float(row: dict[str, Any], candidates: tuple[str, ...]) -> float | None:
    for key in candidates:
        if key in row and row[key] is not None:
            val = row[key]
            if isinstance(val, str) and val.strip() in ("", "nan", "NaN", "null", "NULL"):
                continue
            try:
                fval = float(val)
                if math.isfinite(fval):
                    return fval
            except (TypeError, ValueError):
                continue
    return None


def _convert_epoch_time(
    row: dict[str, Any],
    ref_epoch_jyear: float = GAIA_DR4_REF_EPOCH_JYEAR,
    time_origin: Literal["auto", "gaia_j2010", "ref_epoch", "jd_tcb", "btjd"] = "auto",
) -> tuple[float, float] | None:
    """Return `(t_jyear, t_btjd)` from flexible Gaia DataLink time columns."""
    t_btjd_direct = _pick_float(row, ("t_btjd", "btjd", "time_btjd"))
    t_jyear_direct = _pick_float(row, ("t_jyear", "epoch_jyear", "jyear"))
    if t_btjd_direct is not None and t_jyear_direct is not None:
        return t_jyear_direct, t_btjd_direct

    ref_tcb_jd = float(Time(ref_epoch_jyear, format="jyear", scale="tcb").jd)
    if t_jyear_direct is not None:
        days_since_ref = (t_jyear_direct - ref_epoch_jyear) * 365.25
        return t_jyear_direct, gaia_tcb_days_to_btjd(days_since_ref, ref_epoch_jyear)
    if t_btjd_direct is not None:
        t_tcb_jd = float(Time(t_btjd_direct + BTJD_OFFSET, format="jd", scale="tdb").tcb.jd)
        return ref_epoch_jyear + (t_tcb_jd - ref_tcb_jd) / 365.25, t_btjd_direct

    t_val = _pick_float(
        row,
        (
            "transit_time",
            "g_transit_time",
            "obs_time_tcb",
            "obs_time",
            "time_tcb",
            "bjd_tcb",
            "t_obs",
            "time",
            "epoch",
        ),
    )
    if t_val is None:
        return None

    mode = time_origin
    if mode == "auto":
        if t_val > 2_400_000.0:
            mode = "jd_tcb"
        elif 1990.0 <= t_val <= 2050.0 and any(k in row for k in ("epoch", "obs_time")):
            # Ambiguous 2015-2020 could be jyear or Gaia J2010 days (2015.5 days ~ 2015-07).
            # Gaia J2010 days for 2014-2020 span 1600..3700; 2014..2020 jyear is <= 2025.
            # Prefer gaia_j2010 when column is explicitly transit_time / g_transit_time.
            if "transit_time" in row or "g_transit_time" in row:
                mode = "gaia_j2010"
            else:
                mode = "jyear"  # type: ignore[assignment]
        elif 1200.0 <= t_val <= 6000.0:
            mode = "gaia_j2010"
        else:
            mode = "ref_epoch"

    if mode == "jyear":
        days_since_ref = (t_val - ref_epoch_jyear) * 365.25
        return t_val, gaia_tcb_days_to_btjd(days_since_ref, ref_epoch_jyear)
    if mode == "jd_tcb":
        t_btjd = float(Time(t_val, format="jd", scale="tcb").tdb.jd - BTJD_OFFSET)
        t_jyear = ref_epoch_jyear + (t_val - ref_tcb_jd) / 365.25
        return t_jyear, t_btjd
    if mode == "gaia_j2010":
        jd_tcb = GAIA_EPOCH_J2010_JD + t_val
        t_btjd = float(Time(jd_tcb, format="jd", scale="tcb").tdb.jd - BTJD_OFFSET)
        t_jyear = ref_epoch_jyear + (jd_tcb - ref_tcb_jd) / 365.25
        return t_jyear, t_btjd
    if mode == "btjd":
        t_tcb_jd = float(Time(t_val + BTJD_OFFSET, format="jd", scale="tdb").tcb.jd)
        return ref_epoch_jyear + (t_tcb_jd - ref_tcb_jd) / 365.25, t_val

    # ref_epoch: TCB days since ref_epoch_jyear
    t_btjd = gaia_tcb_days_to_btjd(t_val, ref_epoch_jyear=ref_epoch_jyear)
    t_jyear = ref_epoch_jyear + t_val / 365.25
    return t_jyear, t_btjd


def parse_datalink_epoch_table(
    content: bytes | str,
    product_type: Literal["epoch_astrometry", "epoch_rv", "epoch_photometry"],
    source_id: int | None = None,
    ref_epoch_jyear: float = GAIA_DR4_REF_EPOCH_JYEAR,
    time_origin: Literal["auto", "gaia_j2010", "ref_epoch", "jd_tcb", "btjd"] = "auto",
) -> GaiaEpochAstrometry | GaiaEpochRV | GaiaEpochPhotometry:
    """Parse VOTable, FITS, or CSV Gaia DataLink epoch tables into typed models."""
    rows = _extract_rows_from_table(content)

    if product_type == "epoch_astrometry":
        t_jy: list[float] = []
        t_btjd: list[float] = []
        psi_rad: list[float] = []
        al_pos: list[float] = []
        al_err: list[float] = []
        plx_fac: list[float] = []
        for r in rows:
            conv = _convert_epoch_time(r, ref_epoch_jyear=ref_epoch_jyear, time_origin=time_origin)
            if conv is None:
                continue
            psi = _pick_float(r, ("scan_angle_psi_rad", "scan_angle_rad", "psi_rad"))
            if psi is None:
                psi_deg = _pick_float(r, ("scan_position_angle", "scan_angle_deg", "scan_angle", "psi"))
                psi = math.radians(psi_deg) if psi_deg is not None else None
            pos = _pick_float(
                r,
                ("al_pos_mas", "centroid_pos_al", "al_pos", "al_residual_mas", "residual_al", "delta_al"),
            )
            err = _pick_float(
                r,
                ("al_err_mas", "centroid_pos_error_al", "al_err", "centroid_pos_al_error", "sigma_al"),
            )
            if psi is None or pos is None or err is None or err <= 0.0:
                continue
            pf = _pick_float(r, ("parallax_factor_al", "parallax_factor", "p_al"))
            t_jy.append(conv[0])
            t_btjd.append(conv[1])
            psi_rad.append(psi)
            al_pos.append(pos)
            al_err.append(err)
            plx_fac.append(pf if pf is not None else 0.0)
        return GaiaEpochAstrometry(
            source_id=source_id,
            t_jyear=t_jy,
            t_btjd=t_btjd,
            scan_angle_psi_rad=psi_rad,
            al_pos_mas=al_pos,
            al_err_mas=al_err,
            parallax_factor_al=plx_fac,
        )

    if product_type == "epoch_rv":
        t_jy = []
        t_btjd = []
        rvs: list[float] = []
        rv_errs: list[float] = []
        for r in rows:
            conv = _convert_epoch_time(r, ref_epoch_jyear=ref_epoch_jyear, time_origin=time_origin)
            if conv is None:
                continue
            rv = _pick_float(r, ("rv_kms", "radial_velocity", "rv"))
            rv_err = _pick_float(r, ("rv_err_kms", "radial_velocity_error", "rv_error", "rv_err"))
            if rv is None or rv_err is None or rv_err <= 0.0:
                continue
            t_jy.append(conv[0])
            t_btjd.append(conv[1])
            rvs.append(rv)
            rv_errs.append(rv_err)
        return GaiaEpochRV(
            source_id=source_id,
            t_jyear=t_jy,
            t_btjd=t_btjd,
            rv_kms=rvs,
            rv_err_kms=rv_errs,
        )

    if product_type == "epoch_photometry":
        t_jy = []
        t_btjd = []
        mags: list[float] = []
        fluxes: list[float] = []
        flux_errs: list[float] = []
        band_val = "G"
        for r in rows:
            if "band" in r and str(r["band"]).strip():
                b = str(r["band"]).strip()
                if b.upper() != "G" and band_val == "G":
                    # Prefer G-band photometry when multi-band table is returned.
                    continue
                band_val = b
            conv = _convert_epoch_time(r, ref_epoch_jyear=ref_epoch_jyear, time_origin=time_origin)
            if conv is None:
                continue
            mag = _pick_float(r, ("g_mag", "g_transit_mag", "mag"))
            flux = _pick_float(r, ("g_flux", "g_transit_flux", "flux"))
            flux_err = _pick_float(
                r, ("g_flux_err", "g_transit_flux_error", "flux_error", "flux_err")
            )
            if flux is None and mag is not None:
                flux = 10.0 ** (-0.4 * mag)
                flux_err = flux * 0.002 if flux_err is None else flux_err
            if mag is None and flux is not None and flux > 0.0:
                mag = -2.5 * math.log10(flux)
            if mag is None or flux is None:
                continue
            t_jy.append(conv[0])
            t_btjd.append(conv[1])
            mags.append(mag)
            fluxes.append(flux)
            flux_errs.append(flux_err if flux_err is not None and flux_err > 0.0 else 1e-3 * abs(flux))
        return GaiaEpochPhotometry(
            source_id=source_id,
            band=band_val,
            t_jyear=t_jy,
            t_btjd=t_btjd,
            g_mag=mags,
            g_flux=fluxes,
            g_flux_err=flux_errs,
        )

    raise ValueError(f"Unsupported DataLink epoch product_type: {product_type}")


def resolve_tic_id(
    source_id: int | None,
    ra_deg: float,
    dec_deg: float,
    target_gmag: float | None = None,
    max_sep_arcsec: float = 5.0,
    max_mag_diff: float = 2.5,
    http_client: httpx.Client | None = None,
    timeout_sec: float = 30.0,
) -> int | None:
    """Resolve a Gaia DR4 `source_id` / sky coordinate to a TESS Input Catalog (TIC) ID.

    Queries MAST TIC (`Mast.Catalogs.Tic.Cone`) via HTTP POST, matching first on
    exact Gaia source ID in the TIC `GAIA` column and falling back to the
    nearest match within `max_sep_arcsec` passing magnitude sanity checks.
    """
    owns = http_client is None
    client = http_client or httpx.Client(timeout=timeout_sec)
    try:
        req_payload = {
            "service": "Mast.Catalogs.Tic.Cone",
            "params": {
                "ra": float(ra_deg),
                "dec": float(dec_deg),
                "radius": float(max(max_sep_arcsec, 5.0) / 3600.0),
            },
            "format": "json",
            "pagesize": 50,
            "page": 1,
        }
        resp = client.post(
            MAST_INVOKE_URL,
            data={"request": json.dumps(req_payload)},
        )
        resp.raise_for_status()
        rows = resp.json().get("data", [])
        if not rows:
            return None

        # 1. Exact Gaia ID match (note TIC stores DR2/DR3 Gaia IDs as strings/ints).
        if source_id is not None:
            sid_str = str(int(source_id))
            for r in rows:
                gaia_col = str(r.get("GAIA") or "").strip()
                if gaia_col == sid_str and r.get("ID") is not None:
                    return int(r["ID"])

        # 2. Nearest positional match within max_sep_arcsec + magnitude sanity check.
        best_tic: int | None = None
        best_sep = float("inf")
        for r in rows:
            if r.get("ID") is None or r.get("ra") is None or r.get("dec") is None:
                continue
            sep = angular_separation_arcsec(
                ra_deg, dec_deg, float(r["ra"]), float(r["dec"])
            )
            if sep > max_sep_arcsec:
                continue
            if target_gmag is not None:
                cand_mag = r.get("GAIAmag")
                if cand_mag is None:
                    cand_mag = r.get("Tmag")
                if cand_mag is not None and abs(float(cand_mag) - target_gmag) > max_mag_diff:
                    continue
            if sep < best_sep:
                best_sep = sep
                best_tic = int(r["ID"])
        return best_tic
    finally:
        if owns:
            client.close()


def parse_datalink_votable(xml_text: str) -> list[DataLinkProduct]:
    """Parse an IVOA DataLink VOTable XML response into DataLinkProduct items."""
    root = ET.fromstring(xml_text)
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    fields = [
        f.attrib.get("name", "")
        for f in root.findall(f".//{ns}TABLE/{ns}FIELD")
    ]
    products: list[DataLinkProduct] = []
    for tr in root.findall(f".//{ns}TABLEDATA/{ns}TR"):
        vals = [(td.text or "").strip() for td in tr.findall(f"{ns}TD")]
        row = dict(zip(fields, vals))
        access_url = row.get("access_url", "")
        if not access_url:
            continue
        products.append(
            DataLinkProduct(
                semantics=row.get("semantics", ""),
                access_url=access_url,
                content_type=row.get("content_type") or None,
                description=row.get("description") or None,
            )
        )
    if not products:
        logging.info("DataLink VOTable contained no access_url entries.")
    return products
