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

    max_duration_hours: float = Field(
        default=36.0,
        gt=1.0,
        description=(
            "Maximum transit duration (hours) targeted in blind Mode B sweeps "
            "(extend up to 72 h for evolved subgiants)."
        ),
    )
    window_to_max_duration_ratio: float = Field(
        default=3.0,
        ge=2.5,
        description=(
            "Ratio W / T14_max per Hippke et al. (2019) wotan guidance "
            "(default 3.0 -> W = 4.5 d for T14_max = 36 h)."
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
    min_host_logg: float = Field(
        default=3.5,
        description=(
            "Minimum host log g for blind Mode B (excludes RGB/red-clump "
            "giants prone to granulation-driven false single events)."
        ),
    )

    @property
    def window_length_days(self) -> float:
        """Consistent detrending window derived from W = ratio * T14_max."""
        return (self.max_duration_hours / 24.0) * self.window_to_max_duration_ratio


class MatchedFilterConfig(BaseModel):
    """Parameters for the multi-scale single-transit matched filter."""

    durations_hours: list[float] = Field(
        default_factory=lambda: [
            1.5, 1.85, 2.3, 2.85, 3.55, 4.4, 5.5, 6.85,
            8.5, 10.6, 13.2, 16.5, 20.6, 25.7, 32.0, 36.0,
        ],
        description=(
            "Dense log-spaced duration bank (hours) with adjacent ratio "
            "r <= 1.25 to keep worst-case box-filter SNR loss <= 5.5%."
        ),
    )
    epoch_step_fraction: float = Field(
        default=0.25,
        gt=0.0,
        le=0.5,
        description="Maximum epoch step as a fraction of template duration (<= D/4).",
    )
    ingress_fractions: list[float] = Field(
        default_factory=lambda: [0.05, 0.15, 0.30],
        description="Trapezoidal ingress/duration ratios (tau / T14).",
    )
    min_snr_blind: float = Field(
        default=7.0,
        gt=0.0,
        description=(
            "Nominal blind Mode B SNR floor (to be empirically calibrated "
            "against inverted/scrambled TESS light curves for FAR < 1e-3/star)."
        ),
    )
    min_snr_targeted: float = Field(
        default=6.5,
        gt=0.0,
        description=(
            "Minimum red-noise-calibrated SNR inside a Gaia DR4 Mode A predicted window "
            "(raised from 5.0 -> 6.5 to reject ~5-sigma correlated red-noise fluctuations)."
        ),
    )
    min_transit_prob_mode_a: float = Field(
        default=0.005,
        gt=0.0,
        le=1.0,
        description="Minimum posterior transit probability (0.5%) for Mode A ranking.",
    )


class VettingConfig(BaseModel):
    """Thresholds for deterministic adversarial falsification kill-switches."""

    momentum_dump_buffer_hours: float = Field(
        default=2.0,
        ge=0.0,
        description="Flag dips within this window of a TESS momentum dump (Bit 6).",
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
    warn_planet_radius_rjup: float = Field(
        default=1.5,
        gt=0.5,
        description="Cool-giant (P > 50 d) companion radius WARN threshold (R_Jup).",
    )
    max_planet_radius_rjup: float = Field(
        default=2.0,
        gt=0.5,
        description="Cool-giant (P > 50 d) companion radius FAIL threshold (R_Jup).",
    )
    gaia_neighbor_search_arcsec: float = Field(
        default=150.0,
        gt=0.0,
        description="Default Gaia DR4 blend-budget cone radius (2.5 arcmin = ~7 TESS px).",
    )
    gaia_neighbor_search_bright_arcsec: float = Field(
        default=210.0,
        gt=0.0,
        description="Expanded Gaia DR4 cone radius (3.5 arcmin) for bright hosts (T < 8).",
    )
    # Stellar-rotation (Lomb-Scargle / ACF) guard thresholds
    rotation_ls_power_warn: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Minimum normalized Lomb-Scargle power to WARN on stellar rotation.",
    )
    rotation_ls_power_fail: float = Field(
        default=0.22,
        ge=0.0,
        le=1.0,
        description="Minimum normalized Lomb-Scargle power to FAIL on stellar rotation.",
    )
    rotation_amp_to_depth_warn: float = Field(
        default=0.35,
        gt=0.0,
        description="Rotation semi-amplitude / candidate depth ratio WARN threshold.",
    )
    rotation_amp_to_depth_fail: float = Field(
        default=0.60,
        gt=0.0,
        description="Rotation semi-amplitude / candidate depth ratio FAIL threshold.",
    )
    rotation_acf_peak_confirm: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Minimum ACF local-maximum peak confirming periodic starspot rotation.",
    )
    # Ingress/egress data-gap & post-downlink thermal ramp guard thresholds
    min_gap_days: float = Field(
        default=0.05,
        gt=0.0,
        description="Minimum timestamp gap (days) treated as a true data gap (1.2 hr).",
    )
    max_intransit_gap_frac_warn: float = Field(
        default=0.20,
        gt=0.0,
        le=1.0,
        description="In-transit / ingress / egress gap fraction of T14 for WARN.",
    )
    max_intransit_gap_frac_fail: float = Field(
        default=0.35,
        gt=0.0,
        le=1.0,
        description="In-transit / ingress / egress gap fraction of T14 for FAIL.",
    )
    downlink_gap_days: float = Field(
        default=0.15,
        gt=0.0,
        description=(
            "Minimum gap duration (days) classified as a TESS downlink/orbit gap "
            "(<= 0.18 d to catch Extended Mission 2 ~0.218 d perigee downlink gaps)."
        ),
    )
    post_downlink_buffer_days: float = Field(
        default=1.0,
        ge=0.0,
        description="Post-downlink thermal settling window (days) checked for steep ramps/gaps.",
    )
    post_downlink_ramp_to_depth_warn: float = Field(
        default=0.15,
        gt=0.0,
        description="Post-downlink |slope|*T14 / depth ratio WARN threshold.",
    )
    post_downlink_ramp_to_depth_fail: float = Field(
        default=0.25,
        gt=0.0,
        description="Post-downlink |slope|*T14 / depth ratio FAIL threshold.",
    )
    # Red-noise / minimum-SNR vetting gate thresholds
    min_vetting_snr_red: float = Field(
        default=6.5,
        gt=0.0,
        description="Minimum red-noise-calibrated SNR required to pass deterministic vetting.",
    )
    warn_vetting_snr_red: float = Field(
        default=7.5,
        gt=0.0,
        description="Red-noise-calibrated SNR below which deterministic vetting emits WARN.",
    )
    warn_red_noise_beta: float = Field(
        default=3.0,
        ge=1.0,
        description="Pont et al. (2006) red-noise factor beta_red above which vetting emits WARN.",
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
