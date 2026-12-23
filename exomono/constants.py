"""Shared astronomical, TESS, and Gaia constants used across ExoMono.

Kept dependency-free (pure Python) so both lightweight offline modules
(`exomono/vet`, `exomono/detect`) and data clients (`exomono/data`) share a
single source of truth without pulling in heavy optional C/Cython packages.
"""

from __future__ import annotations

import math

# Physical & astronomical constants (IAU 2015 Resolution B3 / CODATA 2018).
G_SI = 6.67430e-11
M_SUN_KG = 1.98847e30
R_SUN_M = 6.957e8
M_JUP_KG = 1.89813e27
R_JUP_M = 7.1492e7  # IAU 2015 nominal equatorial Jupiter radius
RHO_SUN_CGS = (3.0 * M_SUN_KG * 1e3) / (4.0 * math.pi * (R_SUN_M * 100.0) ** 3)
SECONDS_PER_DAY = 86400.0
HOURS_PER_DAY = 24.0

# TESS Barycentric Julian Date (BTJD = BJD_TDB - 2457000.0).
BTJD_OFFSET = 2457000.0

# TESS detector & SPOC Data Validation physical constants.
# Sources:
# - TESS Instrument Handbook (Vanderspek et al. 2018): 21"/px plate scale,
#   central-pixel saturation onset T ~ 7.5 (drops to ~6.8 on 4-pixel corners).
# - TESS SPOC Data Validation (Twicken et al. 2018): 2.5000" systematic
#   centroid uncertainty floor added in quadrature per axis.
TESS_PIXEL_SCALE_ARCSEC = 21.0
DEFAULT_TESS_PRF_SIGMA_PIX = 0.85  # FWHM ~ 2.0 px (~42")
DEFAULT_TESS_SATURATION_TMAG = 7.5
TESS_SPOC_CENTROID_SYS_FLOOR_ARCSEC = 2.5
TESS_SPOC_CENTROID_SYS_FLOOR_PIX = (
    TESS_SPOC_CENTROID_SYS_FLOOR_ARCSEC / TESS_PIXEL_SCALE_ARCSEC
)

# Verified TESS SPOC QUALITY bitmasks (EXP-TESS-ARC-ICD-0014, Section 9;
# cross-checked against lightkurve.utils.TessQualityFlags in tess_test.py).
FLAG_ATTITUDE_TWEAK = 1  # Bit 1
FLAG_SAFE_MODE = 2  # Bit 2
FLAG_COARSE_POINT = 4  # Bit 3
FLAG_EARTH_POINT = 8  # Bit 4
FLAG_ARGABRIGHTENING = 16  # Bit 5
FLAG_DESAT = 32  # Bit 6 (reaction wheel momentum dump)
FLAG_MANUAL_EXCLUDE = 128  # Bit 8
FLAG_IMPULSIVE_OUTLIER = 512  # Bit 10
FLAG_ARGABRIGHTENING_ON_CCD = 1024  # Bit 11
FLAG_STRAYLIGHT = 2048  # Bit 12 (usable photometry -> WARN at >=50%, FAIL at >=90%)
FLAG_SCATTERED_LIGHT = 4096  # Bit 13 (SPOC ScatteredLightExclude)
# MIT QLP custom quality flag (Bit 30 = 2^30 = 1073741824): LowPrecision / stray-light
# compromised cadence (Huang et al. 2020; Kunimoto et al. 2021).
FLAG_QLP_LOW_PRECISION = 1 << 30

# Severe cadence quality flags that invalidate photometry in-transit.
# Excludes Bit 6 (Desat, handled with a +/- buffer) and Bit 12 (Straylight,
# handled separately: WARN at >=50% and FAIL at >=90% in-transit).
FLAG_SEVERE_MASK = (
    FLAG_ATTITUDE_TWEAK
    | FLAG_SAFE_MODE
    | FLAG_COARSE_POINT
    | FLAG_EARTH_POINT
    | FLAG_ARGABRIGHTENING
    | FLAG_MANUAL_EXCLUDE
    | FLAG_IMPULSIVE_OUTLIER
    | FLAG_ARGABRIGHTENING_ON_CCD
    | FLAG_SCATTERED_LIGHT
)

# Shared photometry/TPF cadence exclusion mask (matches TessQualityFlags.DEFAULT_BITMASK
# treatment of Bit 12 Straylight & Bit 13 ScatteredLight so pixel/cross-pipeline vetting
# still evaluates dips inside straylight/scattered-light windows while excluding severe
# pointing/desat faults).
FLAG_TPF_PHOTOMETRY_BAD_MASK = (FLAG_SEVERE_MASK | FLAG_DESAT) & ~FLAG_SCATTERED_LIGHT
