"""Publication and follow-up export templates (ExoFOP-TESS & RNAAS) for Phase 4a."""

from __future__ import annotations

from exomono.report.dossier import DossierData
from exomono.vet.schema import CheckResult


def _find_check(dossier: DossierData, check_name: str) -> CheckResult | None:
    for chk in dossier.checks:
        if chk.name == check_name:
            return chk
    return None


def _escape_latex(text: str) -> str:
    """Escape special LaTeX characters in plain-text identifiers."""
    out = str(text).replace("\\", r"\textbackslash{}")
    for ch, repl in (
        ("_", r"\_"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
    ):
        out = out.replace(ch, repl)
    return out


def _fmt_metric(chk: CheckResult | None, key: str, fmt: str = ".3f", default: str = "N/A") -> str:
    if chk is None or key not in chk.metrics or chk.metrics[key] is None:
        return default
    val = chk.metrics[key]
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return format(float(val), fmt)
    return str(val)


def render_tfop_metric_block(dossier: DossierData) -> str:
    """Render a LEO-vetter / TFOP-compatible vetting metric block for candidate dossiers."""
    dia = _find_check(dossier, "difference_image_centroid")
    multi_ap = _find_check(dossier, "multi_aperture_sky_ring")
    comov = _find_check(dossier, "comoving_field_centroid")
    xpipe = _find_check(dossier, "cross_pipeline_consistency")
    blend = _find_check(dossier, "gaia_blend_budget")
    morph = _find_check(dossier, "transit_fit_morphology")
    fpp_chk = _find_check(dossier, "fpp_indicative")
    astro = _find_check(dossier, "gaia_epoch_astrometry")
    rv = _find_check(dossier, "gaia_epoch_rv")
    sec = _find_check(dossier, "secondary_eclipse")
    rot = _find_check(dossier, "stellar_rotation")

    lines = [
        "--- TFOP / LEO-Vetter Metric Block ---",
        f"SNR_red:             {f'{dossier.snr_red:.2f}' if dossier.snr_red is not None else 'N/A'}",
        f"Transit Morph:       Rp={_fmt_metric(morph, 'rp_rjup', '.2f')} R_Jup, b={_fmt_metric(morph, 'impact_parameter_b', '.2f')}, v_shaped={_fmt_metric(morph, 'v_shaped')}",
        f"Secondary Eclipse:   max_SNR={_fmt_metric(sec, 'max_secondary_snr', '.2f')} ({sec.status if sec else 'N/A'})",
        f"Stellar Rotation:    LS_power={_fmt_metric(rot, 'ls_power', '.3f')}, amp/depth={_fmt_metric(rot, 'amp_to_depth_ratio', '.2f')} ({rot.status if rot else 'N/A'})",
        f"DIA Centroid:        offset={_fmt_metric(dia, 'centroid_offset_sigma', '.2f')} sigma ({_fmt_metric(dia, 'centroid_offset_arcsec', '.1f')} arcsec, {dia.status if dia else 'N/A'})",
        f"Multi-Ap / Sky Ring: 1x1={_fmt_metric(multi_ap, 'depth_1x1_ppm', '.0f')} / 3x3={_fmt_metric(multi_ap, 'depth_3x3_ppm', '.0f')} / 5x5={_fmt_metric(multi_ap, 'depth_5x5_ppm', '.0f')} ppm, ring_SNR={_fmt_metric(multi_ap, 'outer_ring_snr_drop', '.2f')} ({multi_ap.status if multi_ap else 'N/A'})",
        f"Co-Moving Centroid:  |dr_t|={_fmt_metric(comov, 'target_shift_pix', '.5f')} px, cos={_fmt_metric(comov, 'cosine_similarity', '.3f')}, ratio={_fmt_metric(comov, 'magnitude_ratio', '.2f')} ({comov.status if comov else 'N/A'})",
        f"Cross-Pipeline:      {_fmt_metric(xpipe, 'primary_author')} vs {_fmt_metric(xpipe, 'secondary_author')} (delta={_fmt_metric(xpipe, 'depth_delta_sigma', '.2f')} sigma, {xpipe.status if xpipe else 'N/A'})",
        f"Gaia Blend Budget:   capable={_fmt_metric(blend, 'n_capable_blends', '.0f')}, dilution={_fmt_metric(blend, 'dilution_factor', '.3f', '1.000')}",
        f"Gaia DR4 Dynamics:   RUWE={_fmt_metric(astro, 'ruwe', '.3f')}, RV_Mmax_50={_fmt_metric(rv, 'max_companion_mass_mjup_p50', '.1f')} M_Jup",
        f"Indicative FPP:      FPP_50={_fmt_metric(fpp_chk, 'fpp_p50', '.4f')}, NFPP_50={_fmt_metric(fpp_chk, 'nfpp_p50', '.4f')}",
    ]
    return "\n".join(lines)


def render_latex_parameter_table(dossier: DossierData) -> str:
    """Render a publication-ready AASTeX parameter table for the host, transit, and vetting metrics."""
    dia = _find_check(dossier, "difference_image_centroid")
    morph = _find_check(dossier, "transit_fit_morphology")
    fpp_chk = _find_check(dossier, "fpp_indicative")
    blend = _find_check(dossier, "gaia_blend_budget")

    p_str = (
        f"${dossier.period_p50_days:.1f}^{{+{dossier.period_p84_days - dossier.period_p50_days:.1f}}}_{{-{dossier.period_p50_days - dossier.period_p16_days:.1f}}}$"
        if (
            dossier.period_p50_days is not None
            and dossier.period_p16_days is not None
            and dossier.period_p84_days is not None
        )
        else "N/A"
    )
    tmag_str = f"{dossier.tmag:.2f}" if dossier.tmag is not None else "N/A"
    snr_str = f"{dossier.snr_red:.2f}" if dossier.snr_red is not None else "N/A"
    cand_tex = _escape_latex(dossier.candidate_id)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        rf"\caption{{Summary Parameters and Vetting Metrics for {cand_tex} (TIC {dossier.tic_id})}}",
        r"\begin{tabular}{lcc}",
        r"\hline\hline",
        r"Parameter & Value & Unit \\",
        r"\hline",
        rf"TIC ID & {dossier.tic_id} & \dots \\",
        rf"Gaia DR4 Source ID & {dossier.gaia_dr4_source_id if dossier.gaia_dr4_source_id is not None else 'N/A'} & \dots \\",
        rf"Right Ascension / Declination (ICRS) & {dossier.ra_deg:.5f}, {dossier.dec_deg:.5f} & deg \\",
        rf"TESS Magnitude ($T$) & {tmag_str} & mag \\",
        rf"$T_{{\rm eff}}$ / $\log g$ & {dossier.host_teff_k:.0f} / {dossier.host_logg:.2f} & K / dex \\",
        rf"$R_\star$ / $M_\star$ & {dossier.host_radius_rsun:.2f} / {dossier.host_mass_msun:.2f} & $R_\odot$ / $M_\odot$ \\",
        r"\hline",
        rf"Transit Midpoint ($T_0$) & {dossier.t0_btjd:.5f} & BTJD \\",
        rf"Transit Duration ($T_{{14}}$) & {dossier.duration_hours:.2f} & hr \\",
        rf"Observed Depth ($\delta$) & {dossier.depth_ppm:.0f} & ppm \\",
        rf"Red-Noise SNR & {snr_str} & $\sigma$ \\",
        rf"Implied Companion Radius ($R_p$) & {_fmt_metric(morph, 'rp_rjup', '.2f')} & $R_{{\rm Jup}}$ \\",
        rf"Period Posterior ($P$) & {p_str} & d \\",
        r"\hline",
        rf"DIA Centroid Offset & {_fmt_metric(dia, 'centroid_offset_sigma', '.2f')} & $\sigma$ \\",
        rf"Gaia Aperture Dilution & {_fmt_metric(blend, 'dilution_factor', '.3f', '1.000')} & \dots \\",
        rf"Indicative $\mathrm{{FPP}}_{{50}}$ / $\mathrm{{NFPP}}_{{50}}$ & {_fmt_metric(fpp_chk, 'fpp_p50', '.4f')} / {_fmt_metric(fpp_chk, 'nfpp_p50', '.4f')} & \dots \\",
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def render_exofop_submission(dossier: DossierData) -> str:
    """Generate ExoFOP-TESS upload-ready candidate summary and disposition notes."""
    dia = _find_check(dossier, "difference_image_centroid")
    blend = _find_check(dossier, "gaia_blend_budget")
    morph = _find_check(dossier, "transit_fit_morphology")
    fpp_chk = _find_check(dossier, "fpp_indicative")
    astro = _find_check(dossier, "gaia_epoch_astrometry")
    rv = _find_check(dossier, "gaia_epoch_rv")

    centroid_sig = _fmt_metric(dia, "centroid_offset_sigma", ".2f")
    n_capable = _fmt_metric(blend, "n_capable_blends", ".0f")
    if n_capable == "N/A":
        n_capable = _fmt_metric(blend, "n_capable_neighbors", ".0f")
    dilution = _fmt_metric(blend, "dilution_factor", ".3f", "1.000")
    rp_rjup = _fmt_metric(morph, "rp_rjup", ".2f")
    fpp_p50 = _fmt_metric(fpp_chk, "fpp_p50", ".4f")
    nfpp_p50 = _fmt_metric(fpp_chk, "nfpp_p50", ".4f")
    ruwe = _fmt_metric(astro, "ruwe", ".3f")
    m_max_rv = _fmt_metric(rv, "max_companion_mass_mjup_p50", ".1f")

    p50 = f"{dossier.period_p50_days:.1f}" if dossier.period_p50_days is not None else "N/A"
    p16 = f"{dossier.period_p16_days:.1f}" if dossier.period_p16_days is not None else "N/A"
    p84 = f"{dossier.period_p84_days:.1f}" if dossier.period_p84_days is not None else "N/A"

    chrom_g = next((c for c in dossier.chromaticity if c.band_name == "g'"), None)
    chrom_z = next((c for c in dossier.chromaticity if c.band_name == "z'"), None)
    chrom_note = (
        f"Sloan g'={chrom_g.planet_depth_ppm:.0f} ppm (planet) vs {chrom_g.eb_depth_ppm:.0f} ppm (EB); "
        f"z'={chrom_z.planet_depth_ppm:.0f} ppm (planet) vs {chrom_z.eb_depth_ppm:.0f} ppm (EB)"
        if chrom_g and chrom_z
        else "Chromaticity table pending"
    )

    disp = (
        "PC / CTOI Candidate (pending RV mass confirmation)"
        if dossier.aggregate_status != "FAIL"
        else "FP / Rejected by deterministic vetting"
    )

    lines = [
        "=== ExoFOP-TESS Candidate Submission Summary ===",
        f"Candidate ID:      {dossier.candidate_id}",
        f"TIC ID:            TIC {dossier.tic_id}",
        f"Gaia DR4 ID:       {dossier.gaia_dr4_source_id if dossier.gaia_dr4_source_id is not None else 'N/A'}",
        f"Coordinates (ICRS): RA={dossier.ra_deg:.6f} deg, Dec={dossier.dec_deg:.6f} deg",
        f"Discovery Mode:    {dossier.discovery_mode} (Sector {dossier.sector})",
        f"Proposed Disp.:    {disp} [ExoMono Status: {dossier.aggregate_status}]",
        "",
        "--- Transit Ephemeris & Morphology ---",
        f"T0 (BTJD):         {dossier.t0_btjd:.5f}",
        f"Duration (T14, h): {dossier.duration_hours:.3f}",
        f"Observed Depth:    {dossier.depth_ppm:.1f} ppm",
        f"Implied Radius:    {rp_rjup} R_Jup (dilution factor={dilution})",
        f"Period Posterior:  P50={p50} d [{p16}, {p84}] d",
        "",
        "--- Pixel, Blend, Gaia DR4 & FPP Vetting ---",
        f"DIA Centroid Offset: {centroid_sig} sigma",
        f"Gaia Blend Budget:   {n_capable} capable neighbor(s), dilution={dilution}",
        f"Gaia Astrometry:     RUWE={ruwe}",
        f"Gaia Epoch-RV Mmax:  {m_max_rv} M_Jup (50th pct)",
        f"Statistical Tier:    FPP_INDICATIVE (FPP_50={fpp_p50}, NFPP_50={nfpp_p50}; RV required for CONFIRMED)",
        "",
        "--- Follow-up Notes ---",
        f"Chromaticity Check:  {chrom_note}",
        f"Predicted Windows:   {dossier.predicted_followup_windows}",
        "",
        render_tfop_metric_block(dossier),
    ]
    return "\n".join(lines) + "\n"


def render_rnaas_note(dossier: DossierData) -> str:
    """Generate a structured RNAAS-style LaTeX/Markdown research note draft."""
    dia = _find_check(dossier, "difference_image_centroid")
    fpp_chk = _find_check(dossier, "fpp_indicative")
    morph = _find_check(dossier, "transit_fit_morphology")
    blend = _find_check(dossier, "gaia_blend_budget")

    p_str = (
        f"{dossier.period_p50_days:.1f}^{{+{dossier.period_p84_days - dossier.period_p50_days:.1f}}}_{{-{dossier.period_p50_days - dossier.period_p16_days:.1f}}}\\,\\mathrm{{d}}"
        if (
            dossier.period_p50_days is not None
            and dossier.period_p16_days is not None
            and dossier.period_p84_days is not None
        )
        else "\\mathrm{N/A}"
    )
    rp_str = _fmt_metric(morph, "rp_rjup", ".2f")
    centroid_sig = _fmt_metric(dia, "centroid_offset_sigma", ".2f")
    fpp_p50 = _fmt_metric(fpp_chk, "fpp_p50", ".4f")
    dilution = _fmt_metric(blend, "dilution_factor", ".3f", "1.000")

    win_text = (
        ", ".join(f"[{w[0]:.3f}, {w[1]:.3f}] BTJD" for w in dossier.predicted_followup_windows)
        if dossier.predicted_followup_windows
        else "derived from the window-excluded period posterior"
    )

    cand_tex = _escape_latex(dossier.candidate_id)
    mode_tex = _escape_latex(dossier.discovery_mode)
    status_tex = _escape_latex(dossier.aggregate_status)

    lines = [
        f"% RNAAS Draft Note generated by ExoMono for {dossier.candidate_id}",
        r"\documentclass[modern]{aastex631}",
        r"\begin{document}",
        rf"\title{{TESS + Gaia DR4 Single-Transit Vetting of {cand_tex} (TIC {dossier.tic_id})}}",
        "",
        r"\begin{abstract}",
        (
            f"We report the detection and multi-modal vetting of a long-period transiting "
            f"candidate around TIC {dossier.tic_id} ($T_0 = {dossier.t0_btjd:.4f}$~BTJD, "
            f"$T_{{14}} = {dossier.duration_hours:.2f}$~hr, observed depth ${dossier.depth_ppm:.0f}$~ppm) "
            f"identified via {mode_tex}. Joint TESS window-exclusion and Gaia DR4 "
            f"epoch-astrometry/RVS analysis yield $P = {p_str}$ and $R_p \\approx {rp_str}\\,R_{{\\rm Jup}}$, "
            f"with an indicative period-marginalized false-positive probability $\\mathrm{{FPP}}_{{50}} = {fpp_p50}$ "
            f"(tier \\texttt{{FPP\\_INDICATIVE}}). Radial-velocity confirmation remains required to break the "
            f"substellar/giant-planet radius degeneracy."
        ),
        r"\end{abstract}",
        "",
        r"\section{Observations and Vetting}",
        (
            f"Difference-image PRF centroiding across Sector {dossier.sector} measures an offset of "
            f"${centroid_sig}\\sigma$, and the Gaia DR4 blend budget yields a dilution factor of {dilution}. "
            f"Overall deterministic vetting status is \\texttt{{{status_tex}}}."
        ),
        "",
        r"\section{Pre-Registered Follow-Up Windows and Chromaticity}",
        (
            f"Upcoming transit ephemeris windows fall at {win_text}. "
            "Multi-band photometry in Sloan $g'r'i'z'$ distinguishes an achromatic planetary transit "
            "from a blended cooler eclipsing binary via pre-registered $\\Delta\\delta/\\delta$ limits."
        ),
        "",
        render_latex_parameter_table(dossier),
        r"\end{document}",
    ]
    return "\n".join(lines) + "\n"
