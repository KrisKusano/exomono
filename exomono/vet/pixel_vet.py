"""Pixel-level Difference Image Analysis (DIA) and Gaia DR4 blend-budget vetting.

Implements Phase 3a pixel-level falsification:
1. TESS PRF Difference Image Analysis (camera/CCD/position-dependent PRF hook
   with 2D Gaussian fallback for offline unit tests) measuring centroid offset
   significance via 2D Mahalanobis distance with empirical pixel covariance and
   a realistic WCS/PRF systematic floor.
2. Saturated-star guard integration (downgrades centroid FAIL -> WARN when
   `is_saturated=True`).
3. Adaptive Gaia DR4 blend budget (>= 2.5' cone, 3.5' for T < 8, adaptive Δm
   limit) computing PSF-aperture flux fractions, total dilution factor, and
   flagging any neighbor capable of mimicking the observed transit depth.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Protocol, Sequence

import numpy as np
from pydantic import BaseModel
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from scipy import stats

from exomono import config
from exomono.constants import (
    DEFAULT_TESS_PRF_SIGMA_PIX,
    FLAG_TPF_PHOTOMETRY_BAD_MASK,
    TESS_PIXEL_SCALE_ARCSEC,
    TESS_SPOC_CENTROID_SYS_FLOOR_PIX,
)
from exomono.data.gaia_dr4 import GaiaNeighbor, adaptive_blend_delta_mag
from exomono.vet.schema import CheckResult, CheckStatus

DEFAULT_SYSTEMATIC_CENTROID_FLOOR_PIX = TESS_SPOC_CENTROID_SYS_FLOOR_PIX


class PrfModel(Protocol):
    """Protocol for a 2D TESS Pixel Response Function evaluator."""

    model_type: str

    def evaluate(
        self,
        col_grid: np.ndarray,
        row_grid: np.ndarray,
        cx: float,
        cy: float,
    ) -> np.ndarray:
        """Evaluate normalized PRF on 2D pixel coordinate grids centered at (cx, cy)."""
        ...


@dataclass(frozen=True)
class GaussianPrfModel:
    """Analytic 2D Gaussian PRF model (used as offline fallback and unit-test PRF)."""

    sigma_x_pix: float = DEFAULT_TESS_PRF_SIGMA_PIX
    sigma_y_pix: float = DEFAULT_TESS_PRF_SIGMA_PIX
    model_type: str = "gaussian_fallback"

    def evaluate(
        self,
        col_grid: np.ndarray,
        row_grid: np.ndarray,
        cx: float,
        cy: float,
    ) -> np.ndarray:
        dx = (col_grid - cx) / self.sigma_x_pix
        dy = (row_grid - cy) / self.sigma_y_pix
        val = np.exp(-0.5 * (dx * dx + dy * dy))
        norm = 2.0 * np.pi * self.sigma_x_pix * self.sigma_y_pix
        return val / norm


class TabulatedPrfModel:
    """Interpolated camera/CCD/position-dependent TESS PRF model."""

    model_type: str = "tess_prf"

    def __init__(
        self,
        offset_cols: np.ndarray,
        offset_rows: np.ndarray,
        prf_grid: np.ndarray,
    ) -> None:
        self._interp = RegularGridInterpolator(
            (np.asarray(offset_rows, dtype=float), np.asarray(offset_cols, dtype=float)),
            np.asarray(prf_grid, dtype=float),
            bounds_error=False,
            fill_value=0.0,
        )

    def evaluate(
        self,
        col_grid: np.ndarray,
        row_grid: np.ndarray,
        cx: float,
        cy: float,
    ) -> np.ndarray:
        pts = np.stack([(row_grid - cy).ravel(), (col_grid - cx).ravel()], axis=-1)
        return self._interp(pts).reshape(col_grid.shape)


class LkPrfModel:
    """Thin wrapper around an `lkprf.TESSPRF`-compatible evaluator.

    Calls `prf.evaluate(targets=[(cy, cx)], origin=(row0, col0), shape=shape)`
    directly on the integer-pixel TPF grid so subpixel coordinates and PRF
    width are preserved without grid-spacing distortion.
    """

    model_type: str = "tess_prf"

    def __init__(self, prf_obj: object) -> None:
        self._prf = prf_obj

    def evaluate(
        self,
        col_grid: np.ndarray,
        row_grid: np.ndarray,
        cx: float,
        cy: float,
    ) -> np.ndarray:
        origin_row = float(row_grid[0, 0])
        origin_col = float(col_grid[0, 0])
        arr = np.asarray(
            self._prf.evaluate(  # type: ignore[attr-defined]
                targets=[(float(cy), float(cx))],
                origin=(origin_row, origin_col),
                shape=col_grid.shape,
            ),
            dtype=float,
        )
        if arr.ndim == 3:
            arr = arr[0]
        return arr


_PRF_LOCK = threading.Lock()
_PRF_CACHE: dict[tuple[int, int, int | None], PrfModel] = {}


def load_tess_prf_model(
    camera: int | None = None,
    ccd: int | None = None,
    col_pix: float | None = None,
    row_pix: float | None = None,
    sector: int | None = None,
) -> PrfModel:
    """Attempt to load a camera/CCD/position-dependent TESS PRF via `lkprf`.

    Thread-safe and cached per `(camera, ccd, sector)`. Falls back cleanly to
    `GaussianPrfModel` when `lkprf` or cached PRF FITS files are unavailable.
    """
    if camera is not None and ccd is not None:
        key = (int(camera), int(ccd), int(sector) if sector is not None else None)
        with _PRF_LOCK:
            if key in _PRF_CACHE:
                return _PRF_CACHE[key]
            try:
                import lkprf  # type: ignore[import-not-found]

                prf = lkprf.TESSPRF(camera=camera, ccd=ccd, sector=sector)
                model: PrfModel = LkPrfModel(prf)
                _PRF_CACHE[key] = model
                return model
            except Exception:  # pylint: disable=broad-except
                pass
    return GaussianPrfModel()


class BlendNeighborAssessment(BaseModel):
    """Per-neighbor photometric blend impact inside the TESS aperture."""

    source_id: int
    separation_arcsec: float
    delta_mag: float
    flux_ratio_to_target: float
    aperture_psf_fraction: float
    flux_fraction_in_aperture: float
    max_apparent_depth_ppm: float
    required_eb_depth_frac: float
    capable_of_causing_dip: bool


def compute_difference_image_centroid(
    flux_cube: np.ndarray,
    time_btjd: Sequence[float] | np.ndarray,
    t0_btjd: float,
    duration_hours: float,
    target_col: float,
    target_row: float,
    quality: Sequence[int] | np.ndarray | None = None,
    prf_model: PrfModel | None = None,
    pixel_scale_arcsec: float = TESS_PIXEL_SCALE_ARCSEC,
    systematic_floor_pix: float = DEFAULT_SYSTEMATIC_CENTROID_FLOOR_PIX,
    is_saturated: bool = False,
    cfg: config.VettingConfig | None = None,
) -> CheckResult:
    """Measure difference-image (OOT - IN) PRF centroid offset relative to target."""
    cfg = cfg or config.VettingConfig()
    prf = prf_model or GaussianPrfModel()
    cube = np.asarray(flux_cube, dtype=float)
    t = np.asarray(time_btjd, dtype=float)

    if cube.ndim != 3 or cube.shape[0] != t.size:
        raise ValueError(
            f"flux_cube must have shape (n_times, n_rows, n_cols); got {cube.shape} vs {t.size}."
        )

    n_times, n_rows, n_cols = cube.shape
    good_t = np.isfinite(t)
    if quality is not None and len(quality) == n_times:
        q = np.asarray(quality, dtype=np.int64)
        good_t &= q == 0

    dur_days = max(float(duration_hours) / 24.0, 0.5 / 24.0)
    in_mask = good_t & (np.abs(t - t0_btjd) <= 0.45 * dur_days)
    if int(np.sum(in_mask)) < 3:
        in_mask = good_t & (np.abs(t - t0_btjd) <= 0.50 * dur_days)

    oot_mask = (
        good_t
        & (np.abs(t - t0_btjd) >= 0.65 * dur_days)
        & (np.abs(t - t0_btjd) <= max(2.5 * dur_days, 1.5))
    )
    if int(np.sum(oot_mask)) < 10:
        oot_mask = good_t & (np.abs(t - t0_btjd) >= 0.65 * dur_days)

    n_in = int(np.sum(in_mask))
    n_oot = int(np.sum(oot_mask))
    if n_in < 2 or n_oot < 5:
        return CheckResult(
            name="difference_image_centroid",
            status="WARN",
            score=0.5,
            metrics={
                "n_in_cadences": n_in,
                "n_oot_cadences": n_oot,
                "prf_model_type": prf.model_type,
            },
            explanation=(
                f"Insufficient cadences for difference-image centroiding "
                f"(n_in={n_in}, n_oot={n_oot})."
            ),
        )

    in_cube = cube[in_mask]
    oot_cube = cube[oot_mask]
    in_img = np.nanmean(in_cube, axis=0)
    oot_img = np.nanmean(oot_cube, axis=0)
    diff_img = oot_img - in_img

    # Empirical per-pixel scatter from out-of-transit time series.
    # Use 4-sigma-clipped sample std (ddof=1) rather than raw MAD directly so
    # outlier cadences are rejected while avoiding MAD's ~1.65x higher variance
    # that can randomly over-weight individual pixels in least squares.
    oot_med = np.nanmedian(oot_cube, axis=0)
    oot_mad = 1.4826 * np.nanmedian(np.abs(oot_cube - oot_med), axis=0)
    clip_ok = np.isfinite(oot_cube) & (
        (oot_mad[None, :, :] <= 0.0)
        | (np.abs(oot_cube - oot_med[None, :, :]) <= 4.0 * oot_mad[None, :, :])
    )
    oot_clipped = np.where(clip_ok, oot_cube, np.nan)
    n_clip = np.sum(np.isfinite(oot_clipped), axis=0)
    sigma_pix = np.where(
        n_clip >= 3,
        np.nanstd(oot_clipped, axis=0, ddof=1),
        oot_mad,
    )
    std_fallback = np.nanstd(oot_cube, axis=0)
    sigma_pix = np.where(
        np.isfinite(sigma_pix) & (sigma_pix > 0.0), sigma_pix, std_fallback
    )
    finite_sig = sigma_pix[np.isfinite(sigma_pix) & (sigma_pix > 0.0)]
    if finite_sig.size == 0:
        return CheckResult(
            name="difference_image_centroid",
            status="WARN",
            score=0.5,
            metrics={"n_in_cadences": n_in, "n_oot_cadences": n_oot},
            explanation="Zero or non-finite pixel noise in TPF cube.",
        )
    sig_floor = max(float(np.median(finite_sig)) * 1e-3, 1e-12)
    sigma_pix = np.where(
        np.isfinite(sigma_pix) & (sigma_pix > sig_floor), sigma_pix, float(np.median(finite_sig))
    )
    sigma_diff = sigma_pix * float(np.sqrt(1.0 / n_in + 1.0 / n_oot))

    valid_px = np.isfinite(diff_img) & np.isfinite(sigma_diff) & (sigma_diff > 0.0)
    if int(np.sum(valid_px)) < 6:
        return CheckResult(
            name="difference_image_centroid",
            status="WARN",
            score=0.5,
            metrics={"n_valid_pixels": int(np.sum(valid_px))},
            explanation="Too few valid pixels in difference image.",
        )

    cols, rows = np.meshgrid(
        np.arange(n_cols, dtype=float),
        np.arange(n_rows, dtype=float),
    )

    # Initial guess at peak SNR pixel of the difference image.
    snr_img = np.where(valid_px, diff_img / sigma_diff, -np.inf)
    peak_row, peak_col = np.unravel_index(int(np.argmax(snr_img)), snr_img.shape)
    bg0 = float(np.nanmedian(diff_img[valid_px]))
    peak_val = max(float(diff_img[peak_row, peak_col] - bg0), 1e-6)
    prf_peak = float(
        prf.evaluate(
            np.array([[float(peak_col)]]),
            np.array([[float(peak_row)]]),
            float(peak_col),
            float(peak_row),
        )[0, 0]
    )
    amp0 = peak_val / max(prf_peak, 1e-6)

    def _residuals(params: np.ndarray) -> np.ndarray:
        amp, cx, cy, bg = params
        model = amp * prf.evaluate(cols, rows, cx, cy) + bg
        return ((model - diff_img) / sigma_diff)[valid_px]

    bounds = (
        [0.0, -0.5, -0.5, -np.inf],
        [np.inf, float(n_cols) - 0.5, float(n_rows) - 0.5, np.inf],
    )
    # Try both the peak-SNR pixel and the nominal target position so moderate-SNR
    # transits (where a single noise pixel can exceed the PSF peak pixel) do not
    # get trapped in a spurious noise local minimum; pick strictly by lower cost.
    starts: list[tuple[float, float]] = [(float(peak_col), float(peak_row))]
    t_col_c = float(np.clip(target_col, -0.49, float(n_cols) - 0.51))
    t_row_c = float(np.clip(target_row, -0.49, float(n_rows) - 0.51))
    if np.hypot(t_col_c - peak_col, t_row_c - peak_row) > 0.25:
        starts.append((t_col_c, t_row_c))

    res = None
    for cx0, cy0 in starts:
        cand = least_squares(
            _residuals,
            x0=np.array([amp0, cx0, cy0, bg0], dtype=float),
            bounds=bounds,
            method="trf",
        )
        if res is None or cand.cost < res.cost:
            res = cand
    assert res is not None

    amp_hat, cx_hat, cy_hat, bg_hat = [float(v) for v in res.x]
    dof = max(int(np.sum(valid_px)) - 4, 1)
    chi2_red = float(np.sum(res.fun ** 2) / dof)

    # Parameter covariance from Jacobian (scaled up only if chi2_red > 1).
    jtj = res.jac.T @ res.jac
    cov = np.linalg.pinv(jtj) * max(1.0, chi2_red)
    sigma_amp = float(np.sqrt(max(cov[0, 0], 1e-18)))
    diff_snr = float(amp_hat / sigma_amp) if sigma_amp > 0.0 else 0.0

    # 2x2 centroid covariance + TESS SPOC systematic floor (2.5" default).
    cov_xy = cov[1:3, 1:3] + (systematic_floor_pix ** 2) * np.eye(2)
    dx = cx_hat - float(target_col)
    dy = cy_hat - float(target_row)
    dr_vec = np.array([dx, dy], dtype=float)
    cov_xy_inv = np.linalg.pinv(cov_xy)
    mahal_sq = float(max(0.0, dr_vec @ cov_xy_inv @ dr_vec))
    mahal_dist = float(np.sqrt(mahal_sq))
    p_value = float(np.exp(-0.5 * mahal_sq))
    # Convert exact 2D chi2_2 survival p-value to equivalent two-sided 1D
    # Gaussian sigma so threshold 3.0 truly corresponds to p = 0.0027 (<= 1% FPR).
    if mahal_sq <= 0.0:
        offset_sigma = 0.0
    elif p_value > 1e-300:
        offset_sigma = float(stats.norm.isf(0.5 * p_value))
    else:
        offset_sigma = mahal_dist
    offset_pix = float(np.hypot(dx, dy))
    offset_arcsec = float(offset_pix * pixel_scale_arcsec)

    if diff_snr < 6.0:
        status: CheckStatus = "WARN"
        score = 0.5
        explanation = (
            f"Low difference-image SNR ({diff_snr:.1f} < 6.0); "
            f"centroid offset {offset_arcsec:.1f}\" ({offset_sigma:.1f} sigma) is unreliable."
        )
    elif offset_sigma >= cfg.max_centroid_offset_sigma:
        if is_saturated:
            status = "WARN"
            score = 0.4
            explanation = (
                f"Off-target centroid ({offset_arcsec:.1f}\", {offset_sigma:.1f} sigma) "
                "downgraded to WARN due to saturated-star bleed-column guard."
            )
        elif offset_pix < 1.0 and diff_snr < 10.0:
            status = "WARN"
            score = 0.45
            explanation = (
                f"Sub-pixel centroid offset ({offset_arcsec:.1f}\", {offset_pix:.2f} px, "
                f"{offset_sigma:.1f} sigma) at moderate diff_SNR={diff_snr:.1f} < 10.0 "
                "downgraded to WARN (PRF mismatch risk)."
            )
        else:
            status = "FAIL"
            score = 0.0
            explanation = (
                f"Statistically significant off-target difference-image centroid: "
                f"offset={offset_arcsec:.1f}\" ({offset_pix:.2f} px, {offset_sigma:.1f} sigma, "
                f"p={p_value:.2e}, diff_SNR={diff_snr:.1f})."
            )
    elif offset_sigma >= 2.0:
        status = "WARN"
        score = 0.6
        explanation = (
            f"Marginal difference-image centroid offset: "
            f"{offset_arcsec:.1f}\" ({offset_pix:.2f} px, {offset_sigma:.1f} sigma)."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"Difference-image centroid is consistent with target position "
            f"(offset={offset_arcsec:.1f}\", {offset_sigma:.2f} sigma, diff_SNR={diff_snr:.1f})."
        )

    return CheckResult(
        name="difference_image_centroid",
        status=status,
        score=score,
        metrics={
            "centroid_col": cx_hat,
            "centroid_row": cy_hat,
            "target_col": float(target_col),
            "target_row": float(target_row),
            "dx_pix": float(dx),
            "dy_pix": float(dy),
            "centroid_offset_pix": offset_pix,
            "centroid_offset_arcsec": offset_arcsec,
            "centroid_offset_sigma": offset_sigma,
            "mahalanobis_distance": mahal_dist,
            "centroid_p_value": p_value,
            "diff_image_snr": diff_snr,
            "chi2_reduced": chi2_red,
            "prf_model_type": prf.model_type,
            "is_saturated": bool(is_saturated),
        },
        explanation=explanation,
    )


def _prf_aperture_fraction(
    sep_arcsec: float,
    aperture_radius_arcsec: float,
    prf_sigma_arcsec: float,
    n_grid: int = 41,
) -> float:
    """Fraction of a circular 2D Gaussian PRF at `sep_arcsec` falling inside `aperture_radius_arcsec`."""
    if prf_sigma_arcsec <= 0.0 or aperture_radius_arcsec <= 0.0:
        return 0.0
    if sep_arcsec > aperture_radius_arcsec + 5.0 * prf_sigma_arcsec:
        return 0.0
    # 2D midpoint quadrature over the circular aperture [-R, R]^2.
    coords = np.linspace(
        -aperture_radius_arcsec, aperture_radius_arcsec, n_grid, dtype=float
    )
    step = float(coords[1] - coords[0])
    xx, yy = np.meshgrid(coords, coords)
    inside = (xx * xx + yy * yy) <= (aperture_radius_arcsec ** 2)
    dx = xx[inside] - sep_arcsec
    dy = yy[inside]
    inv_2s2 = 0.5 / (prf_sigma_arcsec ** 2)
    density = np.exp(-(dx * dx + dy * dy) * inv_2s2) / (
        2.0 * np.pi * prf_sigma_arcsec ** 2
    )
    return float(np.clip(np.sum(density) * (step * step), 0.0, 1.0))


def assess_gaia_blends(
    observed_depth_ppm: float,
    neighbors: Sequence[GaiaNeighbor],
    aperture_radius_arcsec: float = 42.0,
    prf_sigma_arcsec: float = DEFAULT_TESS_PRF_SIGMA_PIX * TESS_PIXEL_SCALE_ARCSEC,
    max_eb_depth: float = 1.0,
    target_source_id: int | None = None,
) -> tuple[list[BlendNeighborAssessment], float]:
    """Compute per-neighbor blend capacities and total aperture dilution factor."""
    if observed_depth_ppm <= 0.0:
        raise ValueError("observed_depth_ppm must be positive.")

    eta_target = _prf_aperture_fraction(0.0, aperture_radius_arcsec, prf_sigma_arcsec)
    eta_target = max(eta_target, 1e-6)

    raw_items: list[tuple[GaiaNeighbor, float, float, float]] = []
    total_flux = eta_target
    for nb in neighbors:
        if target_source_id is not None and int(nb.source_id) == int(target_source_id):
            continue
        if nb.flux_ratio_to_target is not None and nb.flux_ratio_to_target > 0.0:
            fr = float(nb.flux_ratio_to_target)
            dmag = (
                float(nb.delta_g_mag)
                if nb.delta_g_mag is not None
                else float(-2.5 * np.log10(fr))
            )
        elif nb.delta_g_mag is not None:
            dmag = float(nb.delta_g_mag)
            fr = float(10.0 ** (-0.4 * dmag))
        else:
            continue
        eta_nb = _prf_aperture_fraction(
            nb.separation_arcsec, aperture_radius_arcsec, prf_sigma_arcsec
        )
        total_flux += fr * eta_nb
        raw_items.append((nb, dmag, fr, eta_nb))

    dilution_factor = float(total_flux / eta_target)
    obs_depth_frac = observed_depth_ppm * 1e-6

    assessments: list[BlendNeighborAssessment] = []
    for nb, dmag, fr, eta_nb in raw_items:
        flux_frac = (fr * eta_nb) / total_flux if total_flux > 0.0 else 0.0
        max_app_ppm = flux_frac * max_eb_depth * 1e6
        req_eb = obs_depth_frac / flux_frac if flux_frac > 0.0 else float("inf")
        capable = bool(max_app_ppm >= observed_depth_ppm)
        assessments.append(
            BlendNeighborAssessment(
                source_id=nb.source_id,
                separation_arcsec=float(nb.separation_arcsec),
                delta_mag=dmag,
                flux_ratio_to_target=fr,
                aperture_psf_fraction=eta_nb,
                flux_fraction_in_aperture=flux_frac,
                max_apparent_depth_ppm=max_app_ppm,
                required_eb_depth_frac=req_eb if np.isfinite(req_eb) else 999.0,
                capable_of_causing_dip=capable,
            )
        )

    assessments.sort(key=lambda a: a.max_apparent_depth_ppm, reverse=True)
    return assessments, dilution_factor


def check_gaia_blend_budget(
    target_tmag: float,
    observed_depth_ppm: float,
    neighbors: Sequence[GaiaNeighbor],
    aperture_radius_arcsec: float | None = None,
    prf_sigma_arcsec: float = DEFAULT_TESS_PRF_SIGMA_PIX * TESS_PIXEL_SCALE_ARCSEC,
    max_eb_depth: float = 1.0,
    target_source_id: int | None = None,
    queried_cone_arcsec: float | None = None,
    cfg: config.VettingConfig | None = None,
) -> CheckResult:
    """Evaluate adaptive Gaia DR4 neighbor blend budget inside the TESS aperture."""
    cfg = cfg or config.VettingConfig()
    is_bright = target_tmag < 8.0
    required_cone_arcsec = (
        cfg.gaia_neighbor_search_bright_arcsec
        if is_bright
        else cfg.gaia_neighbor_search_arcsec
    )
    eff_aperture_arcsec = (
        float(aperture_radius_arcsec)
        if aperture_radius_arcsec is not None
        else (84.0 if is_bright else 42.0)
    )
    delta_mag_limit = adaptive_blend_delta_mag(
        observed_depth_ppm=observed_depth_ppm,
        max_eb_depth=max_eb_depth,
    )

    assessments, dilution_factor = assess_gaia_blends(
        observed_depth_ppm=observed_depth_ppm,
        neighbors=neighbors,
        aperture_radius_arcsec=eff_aperture_arcsec,
        prf_sigma_arcsec=prf_sigma_arcsec,
        max_eb_depth=max_eb_depth,
        target_source_id=target_source_id,
    )
    capable = [a for a in assessments if a.capable_of_causing_dip]
    top = assessments[0] if assessments else None

    cone_too_small = (
        queried_cone_arcsec is not None
        and float(queried_cone_arcsec) < required_cone_arcsec
    )

    if not capable:
        if cone_too_small:
            status: CheckStatus = "WARN"
            score = 0.6
            explanation = (
                f"No capable Gaia DR4 blends found, but queried cone "
                f"({queried_cone_arcsec:.0f}\") is narrower than required "
                f"{required_cone_arcsec:.0f}\" for T={target_tmag:.2f}."
            )
        else:
            status = "PASS"
            score = 1.0
            explanation = (
                f"No resolved Gaia DR4 neighbor within {required_cone_arcsec:.0f}\" "
                f"(aperture={eff_aperture_arcsec:.0f}\", Δm <= {delta_mag_limit:.2f}) "
                f"can reproduce the {observed_depth_ppm:.0f} ppm dip "
                f"(dilution={dilution_factor:.3f})."
            )
    else:
        status = "WARN"
        score = 0.4 if dilution_factor <= 1.5 else 0.2
        explanation = (
            f"{len(capable)} Gaia DR4 neighbor(s) could reproduce the "
            f"{observed_depth_ppm:.0f} ppm dip (strongest: source {capable[0].source_id} "
            f"at {capable[0].separation_arcsec:.1f}\", Δm={capable[0].delta_mag:.2f}, "
            f"max_depth={capable[0].max_apparent_depth_ppm:.0f} ppm, "
            f"dilution={dilution_factor:.3f}). Require DIA/ground follow-up to rule out BEB."
        )

    return CheckResult(
        name="gaia_blend_budget",
        status=status,
        score=score,
        metrics={
            "required_cone_arcsec": float(required_cone_arcsec),
            "queried_cone_arcsec": (
                float(queried_cone_arcsec) if queried_cone_arcsec is not None else None
            ),
            "aperture_radius_arcsec": eff_aperture_arcsec,
            "adaptive_delta_mag_limit": float(delta_mag_limit),
            "n_neighbors_checked": len(assessments),
            "n_capable_blends": len(capable),
            "dilution_factor": float(dilution_factor),
            "top_neighbor_source_id": top.source_id if top else None,
            "top_neighbor_sep_arcsec": top.separation_arcsec if top else None,
            "top_neighbor_max_depth_ppm": top.max_apparent_depth_ppm if top else 0.0,
        },
        explanation=explanation,
    )


def _linear_wing_baseline(
    t: np.ndarray,
    y: np.ndarray,
    in_mask: np.ndarray,
    lw_mask: np.ndarray,
    rw_mask: np.ndarray,
    oot_mask: np.ndarray,
    t0_btjd: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Interpolate local linear OOT baseline across in-transit and OOT cadences."""
    fin = np.isfinite(y)
    lw_ok = lw_mask & fin
    rw_ok = rw_mask & fin
    oot_ok = oot_mask & fin
    if int(np.sum(lw_ok)) >= 3 and int(np.sum(rw_ok)) >= 3:
        tl = float(np.median(t[lw_ok]))
        tr = float(np.median(t[rw_ok]))
        yl = float(np.median(y[lw_ok]))
        yr = float(np.median(y[rw_ok]))
        slope = (yr - yl) / max(tr - tl, 1e-6)
        base_in = yl + slope * (t[in_mask] - tl)
        base_oot = yl + slope * (t[oot_ok] - tl)
        return base_in, base_oot, float(np.nanmedian(base_in))
    if int(np.sum(oot_ok)) >= 10 and float(np.ptp(t[oot_ok])) > 0.2:
        # Single-sided orbit-edge wing: fit linear trend on the available OOT wing.
        coeffs = np.polyfit(t[oot_ok] - float(t0_btjd), y[oot_ok], 1)
        base_in = np.polyval(coeffs, t[in_mask] - float(t0_btjd))
        base_oot = np.polyval(coeffs, t[oot_ok] - float(t0_btjd))
        return base_in, base_oot, float(np.nanmedian(base_in))
    med = float(np.nanmedian(y[oot_ok])) if int(np.sum(oot_ok)) > 0 else float("nan")
    return (
        np.full(int(np.sum(in_mask)), med, dtype=float),
        np.full(int(np.sum(oot_ok)), med, dtype=float),
        med,
    )


def check_multi_aperture_and_sky_ring(
    flux_cube: np.ndarray,
    time_btjd: Sequence[float] | np.ndarray,
    t0_btjd: float,
    duration_hours: float,
    target_col: float,
    target_row: float,
    quality: Sequence[int] | np.ndarray | None = None,
    is_saturated: bool = False,
    reported_depth_ppm: float | None = None,
    cfg: config.VettingConfig | None = None,
) -> CheckResult:
    """Vet 1x1 / 3x3 / 5x5 aperture depth stability, LC-vs-TPF consistency, and outer sky-ring drops.

    Automates four Campaign 2/3 pixel falsification gates:
    - Core pointing-jitter dipole (e.g., TIC 232612846 / TIC 470017283): flux shifts out of
      the 1x1 core into adjacent pixels so `depth_3x3_ppm <= 0` (with `depth_1x1 - depth_3x3 >= 250 ppm`)
      or `depth_5x5_ppm <= 0` with `depth_3x3_ppm < 0.25 * depth_1x1_ppm` while `depth_1x1_ppm > 100`.
    - Core brightening / absent target dip (e.g., TIC 193252158 S36 / TIC 470017283 S24):
      `depth_1x1_ppm <= 0` and `depth_3x3_ppm <= 0` (target brightens or shows zero dip in core).
    - Severe LC-vs-TPF depth mismatch (e.g., TIC 232612846 S16 t1757.54): reported LC depth
      `>= 500 ppm` exceeds the TPF 3x3 depth by `> 5x` (and 5x5 depth `< 0.25 * reported_depth`).
    - Uniform sky-background drop (e.g., TIC 174196657): aperture depth grows
      rapidly with pixel area (`depth_5x5 / max(depth_1x1, 1) > 4.0` with
      `outer_ring_snr_drop >= 3.0`, or `outer_ring_snr_drop >= 3.0` explaining
      >= 50% of the 5x5 flux drop while `depth_5x5 > 1.5 * depth_1x1`).
    """
    del cfg
    cube = np.asarray(flux_cube, dtype=float)
    t = np.asarray(time_btjd, dtype=float)
    if cube.ndim != 3 or cube.shape[0] != t.size:
        raise ValueError(
            f"flux_cube must have shape (n_times, n_rows, n_cols); got {cube.shape} vs {t.size}."
        )

    n_times, n_rows, n_cols = cube.shape
    bad_mask = FLAG_TPF_PHOTOMETRY_BAD_MASK
    good_t = np.isfinite(t)
    if quality is not None and len(quality) == n_times:
        q = np.asarray(quality, dtype=np.int64)
        good_t &= (q & bad_mask) == 0

    dur_days = max(float(duration_hours) / 24.0, 0.5 / 24.0)
    in_mask = good_t & (np.abs(t - t0_btjd) <= 0.45 * dur_days)
    if int(np.sum(in_mask)) < 3:
        in_mask = good_t & (np.abs(t - t0_btjd) <= 0.50 * dur_days)
    if int(np.sum(in_mask)) < 2:
        # Fallback to finite timestamps if all in-transit cadences carried non-zero TPF flags.
        good_t = np.isfinite(t)
        in_mask = good_t & (np.abs(t - t0_btjd) <= 0.50 * dur_days)

    oot_win = max(2.5 * dur_days, 1.0)
    lw_mask = good_t & (t >= t0_btjd - oot_win) & (t <= t0_btjd - 0.65 * dur_days)
    rw_mask = good_t & (t >= t0_btjd + 0.65 * dur_days) & (t <= t0_btjd + oot_win)
    oot_mask = lw_mask | rw_mask
    if int(np.sum(oot_mask)) < 10:
        lw_mask = good_t & (t <= t0_btjd - 0.65 * dur_days)
        rw_mask = good_t & (t >= t0_btjd + 0.65 * dur_days)
        oot_mask = lw_mask | rw_mask

    n_in = int(np.sum(in_mask))
    n_oot = int(np.sum(oot_mask))
    if n_in < 2 or n_oot < 5 or n_rows < 3 or n_cols < 3:
        return CheckResult(
            name="multi_aperture_sky_ring",
            status="WARN",
            score=0.5,
            metrics={"n_in_cadences": n_in, "n_oot_cadences": n_oot},
            explanation=(
                f"Insufficient cadences or stamp size for multi-aperture/sky-ring vetting "
                f"(n_in={n_in}, n_oot={n_oot}, shape=({n_rows}, {n_cols}))."
            ),
        )

    c0 = int(np.clip(round(float(target_col)), 0, n_cols - 1))
    r0 = int(np.clip(round(float(target_row)), 0, n_rows - 1))

    def _aperture_depth(half: int) -> tuple[float, float, float, int]:
        r_lo, r_hi = max(0, r0 - half), min(n_rows, r0 + half + 1)
        c_lo, c_hi = max(0, c0 - half), min(n_cols, c0 + half + 1)
        sub = cube[:, r_lo:r_hi, c_lo:c_hi]
        # Exclude permanently dead/unallocated border pixels while marking any cadence
        # with a transient NaN (e.g., cosmic ray) on an active pixel as NaN instead of 0.
        oot_fin_frac = np.mean(np.isfinite(sub[oot_mask]), axis=0)
        static_valid = oot_fin_frac > 0.5
        if not np.any(static_valid):
            return float("nan"), float("nan"), float("nan"), 0
        n_pix = int(np.sum(static_valid))
        active_vals = sub[:, static_valid]
        any_missing = np.any(~np.isfinite(active_vals), axis=1)
        f_ap = np.where(any_missing, np.nan, np.sum(np.where(np.isfinite(active_vals), active_vals, 0.0), axis=1))
        base_in, base_oot, base_med = _linear_wing_baseline(
            t, f_ap, in_mask, lw_mask, rw_mask, oot_mask, t0_btjd
        )
        in_vals = f_ap[in_mask]
        fin_in = np.isfinite(in_vals) & np.isfinite(base_in)
        if not np.any(fin_in) or not np.isfinite(base_med) or base_med <= 0.0:
            return float("nan"), float("nan"), float("nan"), n_pix
        flux_drop = float(np.mean(base_in[fin_in] - in_vals[fin_in]))
        depth_ppm = float(flux_drop / base_med * 1e6)
        err_ppm = 0.0
        fin_oot_ap = np.isfinite(f_ap[oot_mask])
        if int(np.sum(fin_oot_ap)) >= 5 and base_oot.size == int(np.sum(fin_oot_ap)):
            oot_res_ap = (f_ap[oot_mask][fin_oot_ap] - base_oot) / base_med * 1e6
            oot_res_ap = oot_res_ap[np.isfinite(oot_res_ap)]
            if oot_res_ap.size >= 5:
                med_ap = float(np.median(oot_res_ap))
                sig_ap = float(1.4826 * np.median(np.abs(oot_res_ap - med_ap)))
                if not np.isfinite(sig_ap) or sig_ap <= 0.0:
                    sig_ap = float(np.std(oot_res_ap, ddof=1))
                if np.isfinite(sig_ap) and sig_ap > 0.0:
                    err_ppm = float(
                        sig_ap * np.sqrt(1.0 / max(int(np.sum(fin_in)), 1) + 1.0 / max(oot_res_ap.size, 1))
                    )
        return depth_ppm, err_ppm, flux_drop, n_pix

    depth_1x1, err_1x1, _drop_1x1, _ = _aperture_depth(0)
    depth_3x3, err_3x3, _drop_3x3, _ = _aperture_depth(1)
    depth_5x5, err_5x5, drop_5x5, n_pix_5x5 = _aperture_depth(2)

    # Outer border sky-ring (exclude bright field stars using bottom 60% OOT median pixels).
    ring_mask = np.zeros((n_rows, n_cols), dtype=bool)
    ring_mask[0, :] = True
    ring_mask[-1, :] = True
    ring_mask[:, 0] = True
    ring_mask[:, -1] = True
    # Avoid target pixels on small cutouts.
    ap3_mask = np.zeros((n_rows, n_cols), dtype=bool)
    ap3_mask[max(0, r0 - 1):min(n_rows, r0 + 2), max(0, c0 - 1):min(n_cols, c0 + 2)] = True
    ring_mask &= ~ap3_mask
    if not np.any(ring_mask):
        ring_mask = ~ap3_mask

    oot_slice = cube[oot_mask]
    oot_has_fin = np.any(np.isfinite(oot_slice), axis=0)
    oot_img = np.full((n_rows, n_cols), np.nan, dtype=float)
    if np.any(oot_has_fin):
        oot_img[oot_has_fin] = np.nanmedian(oot_slice[:, oot_has_fin], axis=0)
    ring_vals_oot = oot_img[ring_mask]
    finite_ring = ring_vals_oot[np.isfinite(ring_vals_oot)]
    outer_ring_delta_eps = 0.0
    outer_ring_snr_drop = 0.0
    sky_explained_frac_5x5 = 0.0

    if finite_ring.size >= 4:
        sky_cut = float(np.percentile(finite_ring, 60.0))
        sky_mask = ring_mask & np.isfinite(oot_img) & (oot_img <= sky_cut)
        if int(np.sum(sky_mask)) < 3:
            sky_mask = ring_mask & np.isfinite(oot_img)
        sky_sub = cube[:, sky_mask]
        sky_fin = np.any(np.isfinite(sky_sub), axis=1)
        ring_ts = np.full(n_times, np.nan, dtype=float)
        if np.any(sky_fin):
            ring_ts[sky_fin] = np.nanmean(sky_sub[sky_fin], axis=1)
        b_in, b_oot, _ = _linear_wing_baseline(
            t, ring_ts, in_mask, lw_mask, rw_mask, oot_mask, t0_btjd
        )
        fin_in_r = np.isfinite(ring_ts[in_mask]) & np.isfinite(b_in)
        fin_oot_r = np.isfinite(ring_ts[oot_mask])
        if np.any(fin_in_r) and int(np.sum(fin_oot_r)) >= 5:
            outer_ring_delta_eps = float(np.mean(ring_ts[in_mask][fin_in_r] - b_in[fin_in_r]))
            oot_resid = ring_ts[oot_mask][fin_oot_r] - b_oot
            oot_resid = oot_resid[np.isfinite(oot_resid)]
            if oot_resid.size >= 5:
                med_r = float(np.median(oot_resid))
                sig_r = float(1.4826 * np.median(np.abs(oot_resid - med_r)))
                if not np.isfinite(sig_r) or sig_r <= 0.0:
                    sig_r = float(np.std(oot_resid, ddof=1))
                se_r = sig_r * float(
                    np.sqrt(1.0 / max(int(np.sum(fin_in_r)), 1) + 1.0 / max(oot_resid.size, 1))
                )
                if np.isfinite(se_r) and se_r > 0.0:
                    outer_ring_snr_drop = float((-outer_ring_delta_eps) / se_r)
            if np.isfinite(drop_5x5) and drop_5x5 > 0.0 and outer_ring_delta_eps < 0.0:
                sky_explained_frac_5x5 = float(
                    (n_pix_5x5 * (-outer_ring_delta_eps)) / max(drop_5x5, 1e-9)
                )

    ratio_5x5_to_1x1 = (
        float(depth_5x5 / max(depth_1x1, 1.0))
        if (np.isfinite(depth_5x5) and np.isfinite(depth_1x1))
        else float("nan")
    )

    sig_13 = float(np.hypot(err_1x1, err_3x3)) if (np.isfinite(err_1x1) and np.isfinite(err_3x3)) else 0.0
    sig_15 = float(np.hypot(err_1x1, err_5x5)) if (np.isfinite(err_1x1) and np.isfinite(err_5x5)) else 0.0
    is_core_dipole = bool(
        np.isfinite(depth_1x1)
        and np.isfinite(depth_3x3)
        and depth_1x1 > 100.0
        and (
            (depth_3x3 <= 0.0 and (depth_1x1 - depth_3x3) >= max(250.0, 2.5 * sig_13))
            or (
                np.isfinite(depth_5x5)
                and depth_5x5 <= 0.0
                and depth_3x3 < 0.25 * depth_1x1
                and (depth_1x1 - depth_5x5) >= max(250.0, 2.5 * sig_15)
            )
        )
    )
    rep_d_valid = (
        float(reported_depth_ppm)
        if (reported_depth_ppm is not None and np.isfinite(float(reported_depth_ppm)) and float(reported_depth_ppm) > 0.0)
        else None
    )
    e1_safe = float(err_1x1) if (np.isfinite(err_1x1) and err_1x1 > 0.0) else 0.0
    e3_safe = float(err_3x3) if (np.isfinite(err_3x3) and err_3x3 > 0.0) else 0.0
    is_core_brightening = bool(
        np.isfinite(depth_1x1)
        and np.isfinite(depth_3x3)
        and depth_1x1 <= 0.0
        and depth_3x3 <= 0.0
        and (
            (e1_safe > 0.0 and depth_1x1 <= -2.5 * e1_safe)
            or (e3_safe > 0.0 and depth_3x3 <= -2.5 * e3_safe)
            or (rep_d_valid is not None and (rep_d_valid - depth_3x3) >= max(3.0 * e3_safe, 250.0))
            or (e1_safe == 0.0 and e3_safe == 0.0)
        )
    )
    lc_to_tpf_3x3_ratio: float | None = None
    is_lc_tpf_mismatch = False
    if (
        rep_d_valid is not None
        and rep_d_valid >= 500.0
        and np.isfinite(depth_3x3)
    ):
        rep_d = rep_d_valid
        if depth_3x3 > 0.0:
            lc_to_tpf_3x3_ratio = float(rep_d / depth_3x3)
        else:
            lc_to_tpf_3x3_ratio = float("inf")
        depth_5_small = (not np.isfinite(depth_5x5)) or (depth_5x5 < 0.25 * rep_d)
        sig_mismatch = (rep_d - depth_3x3) >= 3.0 * e3_safe
        if sig_mismatch and (depth_3x3 <= 0.0 or (lc_to_tpf_3x3_ratio > 5.0 and depth_5_small)):
            is_lc_tpf_mismatch = True

    is_sky_drop = bool(
        np.isfinite(depth_5x5)
        and depth_5x5 > 300.0
        and (
            (np.isfinite(ratio_5x5_to_1x1) and ratio_5x5_to_1x1 > 4.0 and outer_ring_snr_drop >= 3.0)
            or (
                outer_ring_snr_drop >= 3.0
                and sky_explained_frac_5x5 >= 0.50
                and np.isfinite(depth_1x1)
                and depth_5x5 > 1.5 * max(depth_1x1, 1.0)
            )
        )
    )

    reasons: list[str] = []
    if is_core_dipole:
        reasons.append(
            f"core pointing-jitter dipole (depth_1x1={depth_1x1:.0f} ppm, "
            f"depth_3x3={depth_3x3:.0f} ppm, depth_5x5={depth_5x5:.0f} ppm)"
        )
    if is_core_brightening:
        reasons.append(
            f"core brightening / absent target dip (depth_1x1={depth_1x1:.0f} ppm, "
            f"depth_3x3={depth_3x3:.0f} ppm, depth_5x5={depth_5x5:.0f} ppm)"
        )
    if is_lc_tpf_mismatch:
        ratio_txt = f"{lc_to_tpf_3x3_ratio:.1f}x" if (lc_to_tpf_3x3_ratio is not None and np.isfinite(lc_to_tpf_3x3_ratio)) else "inf"
        reasons.append(
            f"severe LC-vs-TPF depth mismatch (reported={float(reported_depth_ppm or 0.0):.0f} ppm vs "
            f"TPF 3x3={depth_3x3:.0f} ppm, ratio={ratio_txt})"
        )
    if is_sky_drop:
        reasons.append(
            f"uniform sky-background drop (depth_5x5/1x1={ratio_5x5_to_1x1:.2f}, "
            f"outer_ring={outer_ring_delta_eps:+.2f} e-/s [{outer_ring_snr_drop:.1f} sigma], "
            f"sky_explained_5x5={100.0 * sky_explained_frac_5x5:.0f}%)"
        )

    if reasons:
        if is_saturated:
            status: CheckStatus = "WARN"
            score = 0.4
            explanation = (
                "Multi-aperture/sky-ring anomaly downgraded to WARN due to saturated-star guard: "
                + "; ".join(reasons)
            )
        else:
            status = "FAIL"
            score = 0.0
            explanation = "Pixel multi-aperture/sky-ring falsification: " + "; ".join(reasons)
    elif outer_ring_snr_drop >= 3.0 or (np.isfinite(ratio_5x5_to_1x1) and ratio_5x5_to_1x1 > 3.0 and depth_5x5 > 300.0):
        status = "WARN"
        score = 0.5
        explanation = (
            f"Moderate aperture growth or sky-ring dip (1x1={depth_1x1:.0f}, 3x3={depth_3x3:.0f}, "
            f"5x5={depth_5x5:.0f} ppm; outer_ring_snr_drop={outer_ring_snr_drop:.1f})."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"Stable multi-aperture depth and quiet outer sky ring "
            f"(1x1={depth_1x1:.0f}, 3x3={depth_3x3:.0f}, 5x5={depth_5x5:.0f} ppm; "
            f"outer_ring={outer_ring_delta_eps:+.2f} e-/s [{outer_ring_snr_drop:.1f} sigma])."
        )

    return CheckResult(
        name="multi_aperture_sky_ring",
        status=status,
        score=score,
        metrics={
            "depth_1x1_ppm": float(depth_1x1) if np.isfinite(depth_1x1) else None,
            "depth_3x3_ppm": float(depth_3x3) if np.isfinite(depth_3x3) else None,
            "depth_5x5_ppm": float(depth_5x5) if np.isfinite(depth_5x5) else None,
            "ratio_5x5_to_1x1": float(ratio_5x5_to_1x1) if np.isfinite(ratio_5x5_to_1x1) else None,
            "lc_to_tpf_3x3_ratio": (
                float(lc_to_tpf_3x3_ratio)
                if (lc_to_tpf_3x3_ratio is not None and np.isfinite(lc_to_tpf_3x3_ratio))
                else None
            ),
            "outer_ring_delta_eps": float(outer_ring_delta_eps),
            "outer_ring_snr_drop": float(outer_ring_snr_drop),
            "sky_explained_frac_5x5": float(sky_explained_frac_5x5),
            "is_saturated": bool(is_saturated),
        },
        explanation=explanation,
    )


def check_comoving_field_centroid(
    flux_cube: np.ndarray,
    time_btjd: Sequence[float] | np.ndarray,
    t0_btjd: float,
    duration_hours: float,
    target_col: float,
    target_row: float,
    quality: Sequence[int] | np.ndarray | None = None,
    min_field_star_sep_pix: float = 3.0,
    min_target_shift_pix: float = 0.004,
    min_cos_similarity: float = 0.85,
    is_saturated: bool = False,
    cfg: config.VettingConfig | None = None,
) -> CheckResult:
    """Detect global spacecraft attitude drift via co-moving target & field-star centroids.

    Detects isolated bright field stars inside the TPF cutout at distance >= 3.0 px
    from the target and compares local linear-detrended in-transit centroid shift
    vectors `dr_target` and `dr_field` (automating the TIC 236062374 falsification).
    """
    del cfg
    cube = np.asarray(flux_cube, dtype=float)
    t = np.asarray(time_btjd, dtype=float)
    if cube.ndim != 3 or cube.shape[0] != t.size:
        raise ValueError(
            f"flux_cube must have shape (n_times, n_rows, n_cols); got {cube.shape} vs {t.size}."
        )

    n_times, n_rows, n_cols = cube.shape
    bad_mask = FLAG_TPF_PHOTOMETRY_BAD_MASK
    good_t = np.isfinite(t)
    if quality is not None and len(quality) == n_times:
        q = np.asarray(quality, dtype=np.int64)
        good_t &= (q & bad_mask) == 0

    dur_days = max(float(duration_hours) / 24.0, 0.5 / 24.0)
    in_mask = good_t & (np.abs(t - t0_btjd) <= 0.45 * dur_days)
    if int(np.sum(in_mask)) < 3:
        in_mask = good_t & (np.abs(t - t0_btjd) <= 0.50 * dur_days)
    if int(np.sum(in_mask)) < 2:
        good_t = np.isfinite(t)
        in_mask = good_t & (np.abs(t - t0_btjd) <= 0.50 * dur_days)

    oot_win = max(2.5 * dur_days, 1.5)
    lw_mask = good_t & (t >= t0_btjd - oot_win) & (t <= t0_btjd - 0.65 * dur_days)
    rw_mask = good_t & (t >= t0_btjd + 0.65 * dur_days) & (t <= t0_btjd + oot_win)
    oot_mask = lw_mask | rw_mask
    if int(np.sum(oot_mask)) < 10:
        lw_mask = good_t & (t <= t0_btjd - 0.65 * dur_days)
        rw_mask = good_t & (t >= t0_btjd + 0.65 * dur_days)
        oot_mask = lw_mask | rw_mask
    has_two_sided_wings = int(np.sum(lw_mask)) >= 3 and int(np.sum(rw_mask)) >= 3

    n_in = int(np.sum(in_mask))
    n_oot = int(np.sum(oot_mask))
    if n_in < 2 or n_oot < 5 or n_rows < 5 or n_cols < 5:
        return CheckResult(
            name="comoving_field_centroid",
            status="WARN",
            score=0.5,
            metrics={"n_in_cadences": n_in, "n_oot_cadences": n_oot, "n_field_stars": 0},
            explanation="Insufficient cadences or cutout size for co-moving field centroid vetting.",
        )

    oot_co_slice = cube[oot_mask]
    oot_co_fin = np.any(np.isfinite(oot_co_slice), axis=0)
    oot_img = np.full((n_rows, n_cols), np.nan, dtype=float)
    if np.any(oot_co_fin):
        oot_img[oot_co_fin] = np.nanmedian(oot_co_slice[:, oot_co_fin], axis=0)
    fin_img = oot_img[np.isfinite(oot_img)]
    if fin_img.size < 9:
        return CheckResult(
            name="comoving_field_centroid",
            status="WARN",
            score=0.5,
            metrics={"n_field_stars": 0},
            explanation="Insufficient finite TPF pixels for co-moving field centroid vetting.",
        )

    sky_bg = float(np.percentile(fin_img, 20.0))
    sky_pix = fin_img[fin_img <= np.percentile(fin_img, 60.0)]
    sky_med = float(np.median(sky_pix)) if sky_pix.size else sky_bg
    sky_sig = float(1.4826 * np.median(np.abs(sky_pix - sky_med))) if sky_pix.size else 1.0
    sky_sig = max(sky_sig, 1e-6)

    # Detect isolated bright field stars (>= min_field_star_sep_pix away, interior 3x3 local maxima).
    field_stars: list[tuple[float, int, int]] = []
    for r in range(1, n_rows - 1):
        for c in range(1, n_cols - 1):
            if float(np.hypot(c - target_col, r - target_row)) < float(min_field_star_sep_pix):
                continue
            val = float(oot_img[r, c])
            if not np.isfinite(val):
                continue
            patch = oot_img[r - 1:r + 2, c - 1:c + 2]
            if val >= float(np.nanmax(patch)) and (val - sky_bg) >= max(20.0 * sky_sig, 50.0):
                field_stars.append((val - sky_bg, c, r))
    field_stars.sort(reverse=True)

    cad_has_fin = np.any(np.isfinite(cube), axis=(1, 2))
    bg_t = np.full(n_times, np.nan, dtype=float)
    if np.any(cad_has_fin):
        bg_t[cad_has_fin] = np.nanpercentile(cube[cad_has_fin], 20.0, axis=(1, 2))

    def _measure_shift(c_cen: float, r_cen: float) -> tuple[float, float, float, float, float]:
        c0 = int(np.clip(round(c_cen), 1, n_cols - 2))
        r0 = int(np.clip(round(r_cen), 1, n_rows - 2))
        sub = np.maximum(cube[:, r0 - 1:r0 + 2, c0 - 1:c0 + 2] - bg_t[:, None, None], 0.0)
        cc, rr = np.meshgrid(
            np.arange(c0 - 1, c0 + 2, dtype=float),
            np.arange(r0 - 1, r0 + 2, dtype=float),
        )
        fsum = np.nansum(sub, axis=(1, 2))
        cx = np.where(fsum > 0.0, np.nansum(sub * cc[None, :, :], axis=(1, 2)) / np.maximum(fsum, 1e-12), np.nan)
        cy = np.where(fsum > 0.0, np.nansum(sub * rr[None, :, :], axis=(1, 2)) / np.maximum(fsum, 1e-12), np.nan)

        def _delta_and_se(series: np.ndarray) -> tuple[float, float, float]:
            b_in, b_oot, _ = _linear_wing_baseline(
                t, series, in_mask, lw_mask, rw_mask, oot_mask, t0_btjd
            )
            fin_in = np.isfinite(series[in_mask]) & np.isfinite(b_in)
            fin_oot = np.isfinite(series[oot_mask])
            if not np.any(fin_in) or int(np.sum(fin_oot)) < 5:
                return 0.0, float("inf"), float("inf")
            dval = float(np.mean(series[in_mask][fin_in] - b_in[fin_in]))
            resid_all = series[oot_mask][fin_oot] - b_oot
            t_oot_fin = t[oot_mask][fin_oot]
            ok_res = np.isfinite(resid_all) & np.isfinite(t_oot_fin)
            resid = resid_all[ok_res]
            t_res = t_oot_fin[ok_res]
            if resid.size < 5:
                return dval, float("inf"), float("inf")
            med_r = float(np.median(resid))
            sig = float(1.4826 * np.median(np.abs(resid - med_r)))
            if not np.isfinite(sig) or sig <= 0.0:
                sig = float(np.std(resid, ddof=1))
            se_white = sig * float(
                np.sqrt(1.0 / max(int(np.sum(fin_in)), 1) + 1.0 / max(resid.size, 1))
            )
            # Red-noise-aware uncertainty floor from transit-timescale OOT block means
            # (prevents smooth thermal/DVA flexure on 2-min cadence from producing 10-20 sigma
            # white-noise SNR on 0.001-0.003 px shifts of real bright planets).
            blk_days = max(0.35 * dur_days, 0.08)
            bins = np.floor((t_res - float(t_res[0])) / blk_days).astype(np.int64)
            bmeans = [
                float(np.mean(resid[bins == b]))
                for b in np.unique(bins)
                if int(np.sum(bins == b)) >= 3
            ]
            if len(bmeans) >= 4:
                bm_arr = np.asarray(bmeans, dtype=float)
                se_red = float(1.4826 * np.median(np.abs(bm_arr - float(np.median(bm_arr)))))
            else:
                se_red = se_white
            se_eff = max(se_white, se_red, 1e-9)
            return dval, max(se_white, 1e-9), se_eff

        dx, swx, srx = _delta_and_se(cx)
        dy, swy, sry = _delta_and_se(cy)
        norm = float(np.hypot(dx, dy))
        snr_white = float(np.hypot(dx / swx, dy / swy)) if (np.isfinite(swx) and np.isfinite(swy)) else 0.0
        snr_red = float(np.hypot(dx / srx, dy / sry)) if (np.isfinite(srx) and np.isfinite(sry)) else 0.0
        return dx, dy, norm, snr_red, snr_white

    tdx, tdy, t_norm, t_snr, _t_snr_w = _measure_shift(target_col, target_row)

    if not field_stars:
        return CheckResult(
            name="comoving_field_centroid",
            status="PASS",
            score=1.0,
            metrics={
                "n_field_stars": 0,
                "target_shift_pix": float(t_norm),
                "target_shift_snr": float(t_snr),
                "field_shift_pix": None,
                "field_shift_snr": None,
                "cosine_similarity": None,
                "magnitude_ratio": None,
            },
            explanation=(
                f"No isolated bright field star (>= {min_field_star_sep_pix:.1f} px) in TPF cutout "
                f"(target local centroid shift={t_norm:.5f} px)."
            ),
        )

    best_match: dict[str, float | int | bool] | None = None
    for _peak, fc, fr in field_stars[:5]:
        fdx, fdy, f_norm, f_snr, f_snr_w = _measure_shift(float(fc), float(fr))
        if t_norm <= 0.0 or f_norm <= 0.0:
            cos_sim = 0.0
            mag_ratio = 0.0
        else:
            cos_sim = float((tdx * fdx + tdy * fdy) / (t_norm * f_norm))
            mag_ratio = float(t_norm / f_norm)

        # Criterion 1: Explicit global attitude jump (> min_target_shift_pix, cos > 0.85, 0.5 <= ratio <= 2.0).
        step_fail = bool(
            t_norm > float(min_target_shift_pix)
            and cos_sim > float(min_cos_similarity)
            and 0.5 <= mag_ratio <= 2.0
            and t_snr >= 2.5
            and f_snr >= 2.5
        )
        # Criterion 2: Red-noise-calibrated co-moving local pointing excursion (e.g., TIC 236062374 S15)
        # requiring red-noise-aware target SNR >= 3.0 so smooth 2-min DVA flexure never false-kills.
        excursion_fail = bool(
            t_norm >= 0.0010
            and t_snr >= 3.0
            and f_snr >= 1.0
            and f_snr_w >= 3.0
            and cos_sim > float(min_cos_similarity)
            and 0.4 <= mag_ratio <= 2.5
        )
        triggered = step_fail or excursion_fail
        rec = {
            "field_col": int(fc),
            "field_row": int(fr),
            "field_shift_pix": float(f_norm),
            "field_shift_snr": float(f_snr),
            "cosine_similarity": float(cos_sim),
            "magnitude_ratio": float(mag_ratio),
            "triggered": triggered,
        }
        if best_match is None or (triggered and not best_match["triggered"]) or (
            triggered == best_match["triggered"] and cos_sim > float(best_match["cosine_similarity"])
        ):
            best_match = rec

    assert best_match is not None
    if bool(best_match["triggered"]):
        if is_saturated or not has_two_sided_wings:
            status: CheckStatus = "WARN"
            score = 0.4
            guard_reason = "saturated host" if is_saturated else "one-sided orbit-edge baseline (post-downlink thermal curvature)"
            explanation = (
                f"Co-moving target/field centroid shift downgraded to WARN due to {guard_reason} "
                f"(|dr_t|={t_norm:.5f} px [{t_snr:.1f}s], |dr_f|={best_match['field_shift_pix']:.5f} px "
                f"[{best_match['field_shift_snr']:.1f}s], cos={best_match['cosine_similarity']:+.3f}, "
                f"ratio={best_match['magnitude_ratio']:.2f})."
            )
        else:
            status = "FAIL"
            score = 0.0
            explanation = (
                f"Co-moving global spacecraft attitude drift detected: target shifted "
                f"|dr_t|={t_norm:.5f} px ({t_snr:.1f} sigma) alongside field star "
                f"({best_match['field_col']},{best_match['field_row']}) "
                f"|dr_f|={best_match['field_shift_pix']:.5f} px ({best_match['field_shift_snr']:.1f} sigma), "
                f"cos={best_match['cosine_similarity']:+.3f}, ratio={best_match['magnitude_ratio']:.2f}."
            )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"No co-moving spacecraft attitude drift across {len(field_stars)} field star(s) "
            f"(|dr_t|={t_norm:.5f} px, |dr_f|={best_match['field_shift_pix']:.5f} px, "
            f"cos={best_match['cosine_similarity']:+.3f}, ratio={best_match['magnitude_ratio']:.2f})."
        )

    return CheckResult(
        name="comoving_field_centroid",
        status=status,
        score=score,
        metrics={
            "n_field_stars": len(field_stars),
            "target_shift_pix": float(t_norm),
            "target_shift_snr": float(t_snr),
            "field_col": int(best_match["field_col"]),
            "field_row": int(best_match["field_row"]),
            "field_shift_pix": float(best_match["field_shift_pix"]),
            "field_shift_snr": float(best_match["field_shift_snr"]),
            "cosine_similarity": float(best_match["cosine_similarity"]),
            "magnitude_ratio": float(best_match["magnitude_ratio"]),
            "is_saturated": bool(is_saturated),
        },
        explanation=explanation,
    )
