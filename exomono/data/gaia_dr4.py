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

import json
import math
from typing import Any
import xml.etree.ElementTree as ET

from absl import logging
from astropy.time import Time
import httpx
import numpy as np
from pydantic import BaseModel, Field

from exomono.storage.cache_manager import CacheTier, TieredCacheManager

GAIA_TAP_SYNC_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_DATALINK_URL = "https://gea.esac.esa.int/data-server/datalink/links"

# Reference epochs (in Julian years, TCB): DR3 = J2016.0, DR4 = J2017.5.
GAIA_DR4_REF_EPOCH_JYEAR = 2017.5
BTJD_OFFSET = 2457000.0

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
    """Haversine angular separation between two sky positions in arcseconds."""
    r1, d1 = math.radians(ra1_deg), math.radians(dec1_deg)
    r2, d2 = math.radians(ra2_deg), math.radians(dec2_deg)
    sd = math.sin((d2 - d1) / 2.0)
    sr = math.sin((r2 - r1) / 2.0)
    a = sd * sd + math.cos(d1) * math.cos(d2) * sr * sr
    c = 2.0 * math.asin(min(1.0, math.sqrt(a)))
    return math.degrees(c) * 3600.0


class GaiaDR4Client:
    """Typed client for ESA Gaia DR4 TAP queries and DataLink downloads."""

    def __init__(
        self,
        cache: TieredCacheManager | None = None,
        http_client: httpx.Client | None = None,
        tap_url: str = GAIA_TAP_SYNC_URL,
        datalink_url: str = GAIA_DATALINK_URL,
        timeout_sec: float = 60.0,
    ) -> None:
        self._cache = cache
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout_sec)
        self._tap_url = tap_url
        self._datalink_url = datalink_url

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> GaiaDR4Client:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def query_adql(self, adql: str) -> list[dict[str, Any]]:
        """Execute a synchronous ADQL query and return rows as dicts."""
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
    ) -> list[DataLinkProduct]:
        """Retrieve available DataLink epoch product URLs for a Gaia `source_id`."""
        resp = self._http.get(
            self._datalink_url,
            params={"ID": f"{release} {source_id}"},
        )
        resp.raise_for_status()
        return parse_datalink_votable(resp.text)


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
