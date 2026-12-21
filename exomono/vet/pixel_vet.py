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
