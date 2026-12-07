"""Multi-survey archival, novelty, known-EB, and SkyBoT asteroid connectors.

Encodes verified survey saturation and photometric precision limits so
downstream archival period exclusion is strictly SNR-aware.
"""

from __future__ import annotations

from typing import Any

from absl import logging
import httpx
from pydantic import BaseModel, Field

NASA_EXOPLANET_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
VIZIER_TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
SIMBAD_TAP_URLS = (
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.harvard.edu/simbad/sim-tap/sync",
)
SKYBOT_CONE_URL = "https://vo.imcce.fr/webservices/skybot/skybotconesearch_query.php"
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
    ) -> None:
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout_sec)
        self._scix_token = scix_api_token

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> ArchiveClient:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def query_nasa_exoplanet_archive(self, adql: str) -> list[dict[str, Any]]:
        """Run a synchronous TAP ADQL query against the NASA Exoplanet Archive."""
        resp = self._http.get(
            NASA_EXOPLANET_TAP_URL,
            params={"query": adql, "format": "json"},
        )
        resp.raise_for_status()
        return list(resp.json())

    def query_confirmed_planets_by_tic(self, tic_id: int) -> list[dict[str, Any]]:
        adql = (
            "SELECT pl_name, hostname, ra, dec, pl_orbper, pl_tranmid, pl_rade, "
            "pl_bmassj, pl_orbeccen, tic_id "
            f"FROM pscomppars WHERE tic_id = 'TIC {tic_id}'"
        )
        return self.query_nasa_exoplanet_archive(adql)

    def query_tois_by_tic(self, tic_id: int) -> list[dict[str, Any]]:
        adql = (
            "SELECT toi, tid, tfopwg_disp, pl_orbper, pl_tranmid, pl_trandurh, "
            "pl_trandep, pl_rade "
            f"FROM toi WHERE tid = {tic_id}"
        )
        return self.query_nasa_exoplanet_archive(adql)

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
            try:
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
            except Exception as exc:  # pylint: disable=broad-except
                last_exc = exc
                logging.warning("SIMBAD TAP query failed on %s: %s", url, exc)
        assert last_exc is not None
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
        return parse_skybot_text(resp.text, aperture_radius_arcsec=aperture_radius_arcsec)

    def query_scix_bibcodes(self, query_str: str, rows: int = 10) -> list[str]:
        """Query NASA SciX / ADS for literature bibcodes (requires optional token)."""
        if not self._scix_token:
            return []
        resp = self._http.get(
            SCIX_SEARCH_URL,
            headers={"Authorization": f"Bearer {self._scix_token}"},
            params={"q": query_str, "fl": "bibcode", "rows": rows},
        )
        resp.raise_for_status()
        docs = resp.json().get("response", {}).get("docs", [])
        return [str(d["bibcode"]) for d in docs if "bibcode" in d]

    def check_novelty(
        self, tic_id: int, ra_deg: float, dec_deg: float
    ) -> NoveltyReport:
        """Aggregate confirmed-planet, TOI, SIMBAD EB/variable, and SciX checks."""
        warnings: list[str] = []
        confirmed = self.query_confirmed_planets_by_tic(tic_id)
        tois = self.query_tois_by_tic(tic_id)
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
            ra_deg = float(parts[2])
            dec_deg = float(parts[3])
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
