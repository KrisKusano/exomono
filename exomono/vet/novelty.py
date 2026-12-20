"""Extended novelty, known-EB, and published-candidate cross-match (Phase 3b).

Cross-checks against:
- NASA Exoplanet Archive (`pscomppars` confirmed planets, `toi` TOIs)
- ExoFOP-TESS CTOIs
- TESS EB Catalog (Prsa et al. 2022, J/ApJS/258/16/tess-ebs)
- Gaia vari_eclipsing_binary (Mowlavi et al. 2023, I/358/veb)
- Planet Hunters TESS (Eisner et al. 2021, J/MNRAS/501/4669/table2)
- Hawthorn et al. (2024) duotransits (J/MNRAS/528/1841/table1)
- Binnenfeld et al. (2026) Gaia DR4 x TESS (arXiv:2612.03385)
- SIMBAD, AAVSO VSX (B/vsx/vsx), NASA SciX (ADS).
"""

from __future__ import annotations

from concurrent import futures
from typing import Any, Mapping, Sequence

from absl import logging

from exomono.data.archives import ArchiveClient, NoveltyReport, VIZIER_CATALOGS
from exomono.vet.schema import CheckResult, CheckStatus


def _is_vsx_eclipsing_type(var_type: str) -> bool:
    """Return True if an AAVSO VSX `Type` string denotes an eclipsing binary (not EP)."""
    if not var_type:
        return False
    tokens = [
        tok.strip().upper()
        for part in var_type.replace("+", "/").replace("|", "/").split("/")
        for tok in part.split()
        if tok.strip()
    ]
    for tok in tokens:
        if tok == "EP":
            continue
        if tok in ("E", "EA", "EB", "EW", "EC", "ED", "ESD", "EL"):
            return True
        if tok.startswith(("EA", "EB", "EW")):
            return True
    return False


def _is_simbad_eb_otype(otype: str) -> bool:
    """Return True if a SIMBAD `otype` denotes an eclipsing binary."""
    up = otype.strip().upper()
    return any(tag in up for tag in ("EB*", "ECL", "AL*", "BL*", "WU*"))


def _get_vizier_rows(
    catalog_key: str,
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float,
    archive_client: ArchiveClient | None,
    vizier_rows_by_catalog: Mapping[str, Sequence[dict[str, Any]]] | None,
    warnings: list[str],
) -> list[dict[str, Any]]:
    cat_id = VIZIER_CATALOGS[catalog_key]
    if vizier_rows_by_catalog is not None:
        if catalog_key in vizier_rows_by_catalog:
            return [dict(r) for r in vizier_rows_by_catalog[catalog_key]]
        if cat_id in vizier_rows_by_catalog:
            return [dict(r) for r in vizier_rows_by_catalog[cat_id]]
        return []
    if archive_client is None:
        return []
    try:
        return archive_client.query_vizier_cone(
            cat_id, ra_deg=ra_deg, dec_deg=dec_deg, radius_arcsec=radius_arcsec
        )
    except Exception as exc:  # pylint: disable=broad-except
        warnings.append(f"VizieR {catalog_key} unavailable: {exc}")
        logging.warning("VizieR cone %s failed: %s", cat_id, exc)
        return []


def check_novelty_extended(
    tic_id: int,
    ra_deg: float,
    dec_deg: float,
    t0_btjd: float | None = None,
    archive_client: ArchiveClient | None = None,
    vizier_rows_by_catalog: Mapping[str, Sequence[dict[str, Any]]] | None = None,
    binnenfeld26_matches: Sequence[dict[str, Any]] | None = None,
    ctois_override: Sequence[dict[str, Any]] | None = None,
    source_id: int | None = None,
    radius_arcsec: float = 15.0,
) -> CheckResult:
    """Run extended novelty & known-EB cross-match across all Phase 3b catalogs."""
    del t0_btjd
    warnings: list[str] = []

    if archive_client is not None and vizier_rows_by_catalog is None:
        # Execute independent novelty/EB archive lookups concurrently.
        def _run_base() -> tuple[NoveltyReport, list[str]]:
            try:
                rep = archive_client.check_novelty(tic_id, ra_deg, dec_deg)
                return rep, list(rep.warnings)
            except Exception as exc:  # pylint: disable=broad-except
                return (
                    NoveltyReport(tic_id=tic_id, status="NOVEL", warnings=[str(exc)]),
                    [f"Base novelty lookup unavailable: {exc}"],
                )

        def _run_ctois() -> tuple[list[dict[str, Any]], list[str]]:
            if ctois_override is not None:
                return [dict(r) for r in ctois_override], []
            try:
                return archive_client.query_exofop_ctois(tic_id), []
            except Exception as exc:  # pylint: disable=broad-except
                return [], [f"ExoFOP CTOI lookup unavailable: {exc}"]

        def _run_vizier(ckey: str) -> tuple[list[dict[str, Any]], list[str]]:
            local_w: list[str] = []
            rows = _get_vizier_rows(
                ckey, ra_deg, dec_deg, radius_arcsec, archive_client, None, local_w
            )
            return rows, local_w

        def _run_b26() -> list[dict[str, Any]]:
            if binnenfeld26_matches is not None:
                return [dict(r) for r in binnenfeld26_matches]
            return archive_client.query_binnenfeld26_matches(
                tic_id=tic_id,
                source_id=source_id,
                ra_deg=ra_deg,
                dec_deg=dec_deg,
                radius_arcsec=radius_arcsec,
            )

        with futures.ThreadPoolExecutor(max_workers=4) as pool:
            f_base = pool.submit(_run_base)
            f_ctois = pool.submit(_run_ctois)
            f_tess_eb = pool.submit(_run_vizier, "tess_eb_prsa2022")
            f_gaia_veb = pool.submit(_run_vizier, "gaia_veb_mowlavi2023")
            f_pht = pool.submit(_run_vizier, "pht_eisner2021")
            f_hawthorn = pool.submit(_run_vizier, "hawthorn2024_duotransits")
            f_vsx = pool.submit(_run_vizier, "aavso_vsx")
            f_b26 = pool.submit(_run_b26)

            base_report, w_base = f_base.result()
            ctois, w_ctois = f_ctois.result()
            tess_eb_rows, w_teb = f_tess_eb.result()
            gaia_veb_rows, w_veb = f_gaia_veb.result()
            pht_rows, w_pht = f_pht.result()
            hawthorn_rows, w_haw = f_hawthorn.result()
            vsx_rows, w_vsx = f_vsx.result()
            b26_rows = f_b26.result()
            warnings.extend(w_base + w_ctois + w_teb + w_veb + w_pht + w_haw + w_vsx)
    else:
        if archive_client is not None:
            try:
                base_report = archive_client.check_novelty(tic_id, ra_deg, dec_deg)
                warnings.extend(base_report.warnings)
            except Exception as exc:  # pylint: disable=broad-except
                warnings.append(f"Base novelty lookup unavailable: {exc}")
                base_report = NoveltyReport(tic_id=tic_id, status="NOVEL", warnings=[str(exc)])
        else:
            base_report = NoveltyReport(tic_id=tic_id, status="NOVEL")

        # 1. ExoFOP-TESS CTOIs
        ctois = []
        if ctois_override is not None:
            ctois = [dict(r) for r in ctois_override]
        elif archive_client is not None:
            try:
                ctois = archive_client.query_exofop_ctois(tic_id)
            except Exception as exc:  # pylint: disable=broad-except
                warnings.append(f"ExoFOP CTOI lookup unavailable: {exc}")

        # 2. VizieR catalogs (TESS EB, Gaia VEB, PHT, Hawthorn24, AAVSO VSX)
        tess_eb_rows = _get_vizier_rows(
            "tess_eb_prsa2022", ra_deg, dec_deg, radius_arcsec, archive_client, vizier_rows_by_catalog, warnings
        )
        gaia_veb_rows = _get_vizier_rows(
            "gaia_veb_mowlavi2023", ra_deg, dec_deg, radius_arcsec, archive_client, vizier_rows_by_catalog, warnings
        )
        pht_rows = _get_vizier_rows(
            "pht_eisner2021", ra_deg, dec_deg, radius_arcsec, archive_client, vizier_rows_by_catalog, warnings
        )
        hawthorn_rows = _get_vizier_rows(
            "hawthorn2024_duotransits", ra_deg, dec_deg, radius_arcsec, archive_client, vizier_rows_by_catalog, warnings
        )
        vsx_rows = _get_vizier_rows(
            "aavso_vsx", ra_deg, dec_deg, radius_arcsec, archive_client, vizier_rows_by_catalog, warnings
        )

        # 3. Binnenfeld et al. (2026) Gaia DR4 x TESS
        if binnenfeld26_matches is not None:
            b26_rows = [dict(r) for r in binnenfeld26_matches]
        elif archive_client is not None:
            b26_rows = archive_client.query_binnenfeld26_matches(
                tic_id=tic_id, source_id=source_id, ra_deg=ra_deg, dec_deg=dec_deg, radius_arcsec=radius_arcsec
            )
        else:
            b26_rows = []

    # 4. Separate true EBs from non-EB stellar variability in SIMBAD & VSX
    simbad_ebs = [
        r for r in base_report.known_ebs_or_vars if _is_simbad_eb_otype(str(r.get("otype", "")))
    ]
    simbad_non_eb_vars = [
        r for r in base_report.known_ebs_or_vars if not _is_simbad_eb_otype(str(r.get("otype", "")))
    ]
    vsx_ebs = [
        r
        for r in vsx_rows
        if _is_vsx_eclipsing_type(str(r.get("Type") or r.get("type") or ""))
    ]
    vsx_non_eb_vars = [
        r
        for r in vsx_rows
        if not _is_vsx_eclipsing_type(str(r.get("Type") or r.get("type") or ""))
    ]

    n_confirmed = len(base_report.confirmed_planets)
    n_tois = len(base_report.tois)
    n_ctois = len(ctois)
    n_known_ebs = len(tess_eb_rows) + len(gaia_veb_rows) + len(vsx_ebs) + len(simbad_ebs)
    n_pht = len(pht_rows)
    n_hawthorn = len(hawthorn_rows)
    n_b26 = len(b26_rows)
    n_bibcodes = len(base_report.literature_bibcodes)
    n_non_eb_vars = len(simbad_non_eb_vars) + len(vsx_non_eb_vars)

    # Strict novelty decision hierarchy:
    # 1. KNOWN_PLANET -> WARN (never FAIL even if SIMBAD has V*/RotV!)
    # 2. KNOWN_EB (when not KNOWN_PLANET) -> FAIL
    # 3. KNOWN_TOI / CTOI / PHT / Hawthorn24 / Binnenfeld26 / non-EB variability -> WARN
    # 4. NOVEL -> PASS
    if n_confirmed > 0:
        novelty_status = "KNOWN_PLANET"
        is_novel = False
        status: CheckStatus = "WARN"
        score = 0.7
        names = ", ".join(str(p.get("pl_name", "?")) for p in base_report.confirmed_planets[:3])
        explanation = (
            f"Known confirmed planet(s) in NASA Exoplanet Archive ({names}); "
            f"TOIs={n_tois}, CTOIs={n_ctois}, bibcodes={n_bibcodes}."
        )
    elif n_known_ebs > 0:
        novelty_status = "KNOWN_EB"
        is_novel = False
        status = "FAIL"
        score = 0.0
        eb_sources: list[str] = []
        if tess_eb_rows:
            eb_sources.append(f"TESS_EB({len(tess_eb_rows)})")
        if gaia_veb_rows:
            eb_sources.append(f"Gaia_VEB({len(gaia_veb_rows)})")
        if vsx_ebs:
            eb_sources.append(f"VSX_EB({len(vsx_ebs)})")
        if simbad_ebs:
            eb_sources.append(f"SIMBAD_EB({len(simbad_ebs)})")
        explanation = (
            f"Known eclipsing binary in {', '.join(eb_sources)}: "
            "rejected by known-EB kill list."
        )
    elif (n_tois + n_ctois + n_pht + n_hawthorn + n_b26 + n_non_eb_vars) > 0:
        is_novel = False
        status = "WARN"
        score = 0.55
        tags: list[str] = []
        if n_tois:
            tags.append(f"TOI({n_tois})")
        if n_ctois:
            tags.append(f"CTOI({n_ctois})")
        if n_pht:
            tags.append(f"PHT({n_pht})")
        if n_hawthorn:
            tags.append(f"Hawthorn24({n_hawthorn})")
        if n_b26:
            tags.append(f"Binnenfeld26({n_b26})")
        if n_non_eb_vars:
            tags.append(f"Variability({n_non_eb_vars})")
        if n_tois > 0 or n_ctois > 0:
            novelty_status = "KNOWN_TOI"
        elif n_pht > 0 or n_hawthorn > 0 or n_b26 > 0:
            novelty_status = "KNOWN_CANDIDATE"
        else:
            novelty_status = "KNOWN_VAR"
        explanation = (
            f"Previously cataloged candidate or non-EB variable: {', '.join(tags)}."
        )
    else:
        novelty_status = "NOVEL"
        is_novel = True
        status = "PASS"
        score = 1.0
        explanation = (
            f"Novel target: no matches across Exoplanet Archive, TOI/CTOI, TESS EB, "
            f"Gaia VEB, PHT, Hawthorn24, Binnenfeld26, SIMBAD EB/Var, or VSX (bibcodes={n_bibcodes})."
        )

    if warnings:
        explanation += f" (warnings: {'; '.join(warnings[:2])})"

    return CheckResult(
        name="novelty_crossmatch",
        status=status,
        score=score,
        metrics={
            "novelty_status": novelty_status,
            "is_novel": is_novel,
            "n_confirmed_planets": int(n_confirmed),
            "n_tois": int(n_tois),
            "n_ctois": int(n_ctois),
            "n_known_ebs": int(n_known_ebs),
            "n_pht_matches": int(n_pht),
            "n_hawthorn24_matches": int(n_hawthorn),
            "n_binnenfeld26_matches": int(n_b26),
            "n_bibcodes": int(n_bibcodes),
        },
        explanation=explanation,
    )
