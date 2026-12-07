"""Pipeline configuration, absl flags, and deterministic config hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from absl import flags
from pydantic import BaseModel, Field

CACHE_DIR = flags.DEFINE_string(
    "cache_dir",
    "cache",
    "Root directory for ExoMono's SQLite metadata DB and tiered archival cache.",
)
CACHE_MAX_GB = flags.DEFINE_float(
    "cache_max_gb",
    50.0,
    "Maximum disk budget (in GB) for the local archival cache. Tier-1 "
    "(catalogs, light curves) are pinned; Tier-2 (raw TPFs/cutouts) are "
    "LRU-evicted when approaching this limit.",
)
OUTPUT_FORMAT = flags.DEFINE_enum(
    "output_format",
    "markdown",
    ["json", "markdown"],
    "Structured output format for CLI binaries (use 'json' for LLM agents).",
)
SCIX_API_TOKEN = flags.DEFINE_string(
    "scix_api_token",
    "",
    "Optional NASA SciX / ADS API token for bibliographic novelty checks.",
)


class DetrendConfig(BaseModel):
    """Parameters for long-duration-safe light-curve detrending."""

    window_length_days: float = Field(
        default=4.0,
        gt=0.5,
        description=(
            "Biweight/spline window length in days. Kept wide (3.5-5.0 d) so "
            "24-hour long-period transits like TOI-2180 b are not flattened."
        ),
    )
    break_tolerance_days: float = Field(
        default=0.5,
        gt=0.0,
        description="Gap threshold (days) at which to split TESS orbit segments.",
    )
    iterative_sigma_clip: float = Field(
        default=3.0,
        gt=1.0,
        description="Lower-tail sigma threshold masked before pass-2 detrending.",
    )


class MatchedFilterConfig(BaseModel):
    """Parameters for the multi-scale single-transit matched filter."""

    durations_hours: list[float] = Field(
        default_factory=lambda: [1.5, 2.5, 4.0, 6.0, 9.0, 13.0, 18.0, 25.0, 34.0],
        description="Log-spaced transit duration bank in hours.",
    )
    ingress_fractions: list[float] = Field(
        default_factory=lambda: [0.05, 0.15, 0.30],
        description="Trapezoidal ingress/duration ratios (tau / T14).",
    )
    min_snr_blind: float = Field(
        default=7.0,
        gt=0.0,
        description="Minimum red-noise-calibrated SNR for blind Mode B scans.",
    )
    min_snr_targeted: float = Field(
        default=5.0,
        gt=0.0,
        description="Minimum SNR inside a Gaia DR4 Mode A predicted window.",
    )


class VettingConfig(BaseModel):
    """Thresholds for deterministic adversarial falsification kill-switches."""

    momentum_dump_buffer_hours: float = Field(
        default=2.0,
        ge=0.0,
        description="Flag dips within this window of a TESS momentum dump.",
    )
    sector_edge_buffer_days: float = Field(
        default=0.5,
        ge=0.0,
        description="Flag dips within this window of a sector or orbit edge.",
    )
    max_centroid_offset_sigma: float = Field(
        default=3.0,
        gt=0.0,
        description="Difference-image centroid offset threshold (sigma) for FAIL.",
    )
    max_planet_radius_rjup: float = Field(
        default=2.2,
        gt=0.5,
        description="Companion radius upper limit (R_Jup) before EB warning/fail.",
    )
    gaia_neighbor_search_arcsec: float = Field(
        default=60.0,
        gt=0.0,
        description="Cone radius (arcsec) for Gaia DR4 blend budget calculation.",
    )


class PipelineConfig(BaseModel):
    """Top-level immutable configuration for an ExoMono run."""

    cache_dir: Path = Field(default=Path("cache"))
    cache_max_gb: float = Field(default=50.0, gt=0.0)
    output_format: Literal["json", "markdown"] = "markdown"
    detrend: DetrendConfig = Field(default_factory=DetrendConfig)
    matched_filter: MatchedFilterConfig = Field(default_factory=MatchedFilterConfig)
    vetting: VettingConfig = Field(default_factory=VettingConfig)

    @property
    def db_path(self) -> Path:
        return self.cache_dir / "exomono.db"

    def config_hash(self) -> str:
        """Return a deterministic SHA-256 hash of scientific parameters."""
        payload = self.model_dump(
            mode="json",
            exclude={"cache_dir", "cache_max_gb", "output_format"},
        )
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config_from_flags() -> PipelineConfig:
    """Build a PipelineConfig from parsed absl.flags values."""
    return PipelineConfig(
        cache_dir=Path(CACHE_DIR.value),
        cache_max_gb=CACHE_MAX_GB.value,
        output_format=OUTPUT_FORMAT.value,
    )
