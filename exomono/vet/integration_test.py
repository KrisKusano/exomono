"""Live network integration benchmarks for Phase 3b vetting (positive & real-sky negative controls).

Run with:
    .venv\\Scripts\\python.exe exomono\\vet\\integration_test.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from absl.testing import absltest
import httpx
import lightkurve as lk
import numpy as np

from exomono import config
from exomono.cli import vet_candidate
from exomono.constants import BTJD_OFFSET, RHO_SUN_CGS
from exomono.data import archives
from exomono.data import tess
from exomono.detect import detrend
from exomono.storage import cache_manager
from exomono.storage import db
from exomono.vet import instrumental
from exomono.vet import novelty
from exomono.vet import physics
from exomono.vet import pixel_vet
from exomono.vet.schema import aggregate_status


class VettingIntegrationTest(absltest.TestCase):

    def test_positive_controls_pass_deterministic_fail_gating(self):
        """Confirmed long-period mono/duotransit planets must not trigger deterministic FAIL."""
        root = Path(self.create_tempdir().full_path)
        with archives.ArchiveClient(timeout_sec=30.0) as arch:
            rows = arch.query_nasa_exoplanet_archive(
                "SELECT pl_name, tic_id, ra, dec, pl_orbper, pl_tranmid, "
                "pl_trandur, pl_trandep, st_rad, st_mass, st_logg, st_dens, sy_tmag "
                "FROM pscomppars "
                "WHERE pl_name IN ('TOI-2180 b','TOI-2010 b','TOI-4562 b','TOI-4600 c')"
            )
        by_name = {r["pl_name"]: r for r in rows}
        self.assertIn("TOI-2180 b", by_name)
        self.assertIn("TOI-2010 b", by_name)
        self.assertIn("TOI-4562 b", by_name)
        self.assertIn("TOI-4600 c", by_name)

        sector_map = {
            "TOI-2180 b": 19,
            "TOI-2010 b": 15,
            "TOI-4562 b": 34,
            "TOI-4600 c": 53,
        }

        with db.ExoMonoDB(root / "pos.db") as store:
            cache = cache_manager.TieredCacheManager(root / "cache", store)
            t_client = tess.TessClient(cache=cache)
            with archives.ArchiveClient(timeout_sec=30.0) as arch:
                for pl_name, row in by_name.items():
                    tic_id = int(str(row["tic_id"]).replace("TIC", "").strip())
                    t0_btjd = float(row["pl_tranmid"]) - BTJD_OFFSET
                    orb_per = float(row["pl_orbper"] or 200.0)
                    dur_hr = float(row["pl_trandur"] or 10.0)
                    depth_ppm = float(row["pl_trandep"] or 0.5) * 1e4
                    sec = sector_map[pl_name]

                    lcs = t_client.fetch_lightcurves(
                        tic_id=tic_id,
                        authors=("SPOC", "TESS-SPOC", "QLP"),
                        sectors=[sec],
                    )
                    t_arr = f_arr = fe_arr = q_arr = None
                    if lcs:
                        lc = lcs[0]
                        raw_t = np.asarray(lc.time_btjd, dtype=float)
                        raw_f = np.asarray(lc.flux, dtype=float)
                        raw_fe = np.asarray(lc.flux_err, dtype=float)
                        raw_q = np.asarray(lc.quality, dtype=np.int64)
                        good = tess.quality_good_mask(raw_q) & np.isfinite(raw_t) & np.isfinite(raw_f)
                        if int(np.sum(good)) >= 20:
                            det = detrend.detrend_lightcurve(
                                raw_t[good], raw_f[good], cfg=config.DetrendConfig()
                            )
                            t_arr = det.time_btjd
                            f_arr = det.detrended_flux
                            med_raw = float(np.median(raw_f[good]))
                            fe_arr = (raw_fe[good] / med_raw) if med_raw > 0 else raw_fe[good]
                            q_arr = raw_q[good]
                            if not (float(t_arr.min()) <= t0_btjd <= float(t_arr.max())):
                                t0_btjd = t0_btjd + round((float(np.median(t_arr)) - t0_btjd) / orb_per) * orb_per

                    results, _post = vet_candidate.run_vetting_gauntlet(
                        tic_id=tic_id,
                        t0_btjd=t0_btjd,
                        duration_hours=dur_hr,
                        depth_ppm=depth_ppm,
                        sector=sec,
                        ra_deg=float(row["ra"]),
                        dec_deg=float(row["dec"]),
                        tmag=float(row.get("sy_tmag") or 10.0),
                        host_radius_rsun=float(row.get("st_rad") or 1.0),
                        host_mass_msun=float(row.get("st_mass") or 1.0),
                        host_logg=float(row.get("st_logg") or 4.4),
                        rho_star_cgs=float(row.get("st_dens") or RHO_SUN_CGS),
                        time_btjd=t_arr,
                        flux=f_arr,
                        flux_err=fe_arr,
                        quality=q_arr,
                        archive_client=arch,
                        vizier_rows_by_catalog={},
                    )
                    agg = aggregate_status(results)
                    self.assertNotEqual(
                        agg,
                        "FAIL",
                        msg=f"Positive control {pl_name} failed checks: {[r.name for r in results if r.status == 'FAIL']}",
                    )
                    nov = next(r for r in results if r.name == "novelty_crossmatch")
                    self.assertEqual(nov.metrics["novelty_status"], "KNOWN_PLANET")

    def test_real_sky_negative_control_1_momentum_dump_glitch_fails(self):
        """Real SPOC Bit-6 (Desat) cadence on TIC 298663873 Sector 19 must FAIL."""
        root = Path(self.create_tempdir().full_path)
        with db.ExoMonoDB(root / "desat.db") as store:
            cache = cache_manager.TieredCacheManager(root / "cache", store)
            lcs = tess.TessClient(cache=cache).fetch_lightcurves(
                tic_id=298663873, authors=("SPOC",), sectors=[19]
            )
        self.assertNotEmpty(lcs)
        lc = lcs[0]
        desat_times = tess.extract_momentum_dump_times(lc.time_btjd, lc.quality)
        self.assertNotEmpty(desat_times)

        res = instrumental.check_quality_and_pointing(
            time_btjd=lc.time_btjd,
            t0_btjd=float(desat_times[len(desat_times) // 2]),
            duration_hours=4.0,
            quality=lc.quality,
            sap_bkg=lc.sap_bkg or None,
            pos_corr1=lc.pos_corr1 or None,
            pos_corr2=lc.pos_corr2 or None,
        )
        self.assertEqual(res.status, "FAIL")
        self.assertLessEqual(res.metrics["nearest_desat_hours"], 2.0)

    def test_real_sky_negative_control_2_ccd_wide_systematic_fails(self):
        """Real Sector 19 Cam 1 CCD 4 SPOC stars sharing a real Desat epoch trigger CCD FAIL."""
        root = Path(self.create_tempdir().full_path)
        # Query live MIT TESS Sector 19 2-minute SPOC target list for Camera 1, CCD 4 stars
        resp = httpx.get(
            "https://tess.mit.edu/wp-content/uploads/all_targets_S019_v1.csv",
            timeout=20.0,
        )
        resp.raise_for_status()
        ccd_tics: list[int] = []
        for line in resp.text.splitlines():
            if not line or line.startswith("#") or line.startswith("TICID"):
                continue
            parts = line.split(",")
            if len(parts) >= 3 and parts[1].strip() == "1" and parts[2].strip() == "4":
                ccd_tics.append(int(parts[0].strip()))
                if len(ccd_tics) >= 8:
                    break
        self.assertGreaterEqual(len(ccd_tics), 6)

        events: list[instrumental.CcdEvent] = []
        target_t0: float | None = None

        with db.ExoMonoDB(root / "ccd.db") as store:
            cache = cache_manager.TieredCacheManager(root / "cache", store)
            t_client = tess.TessClient(cache=cache)
            for tid in ccd_tics:
                lcs = t_client.fetch_lightcurves(tic_id=tid, authors=("SPOC",), sectors=[19])
                if not lcs:
                    continue
                desat = tess.extract_momentum_dump_times(lcs[0].time_btjd, lcs[0].quality)
                if desat.size == 0:
                    continue
                if target_t0 is None:
                    target_t0 = float(desat[0])
                idx = int(np.argmin(np.abs(desat - target_t0)))
                events.append(
                    instrumental.CcdEvent(
                        tic_id=tid,
                        sector=19,
                        camera=1,
                        ccd=4,
                        t0_btjd=float(desat[idx]),
                        duration_hours=2.0,
                    )
                )
                if len(events) >= 6:
                    break

        self.assertIsNotNone(target_t0)
        self.assertGreaterEqual(len(events), 5)
        res = instrumental.check_ccd_coincidence(
            t0_btjd=target_t0,
            sector=19,
            camera=1,
            ccd=4,
            batch_events=events,
            target_tic_id=events[0].tic_id,
        )
        self.assertEqual(res.status, "FAIL")
        self.assertGreaterEqual(res.metrics["coincident_other_stars"], 4)

    def test_real_sky_negative_control_3_asteroid_crossing_flagged(self):
        """Live IMCCE SkyBoT cone at an ecliptic TESS Sector 44 coordinate/epoch flags SSO."""
        epoch_btjd = 2500.0
        epoch_jd = epoch_btjd + BTJD_OFFSET
        with archives.ArchiveClient(timeout_sec=30.0) as arch:
            matches = arch.query_skybot_asteroids(
                ra_deg=90.0,
                dec_deg=23.4,
                epoch_jd=epoch_jd,
                aperture_radius_arcsec=60.0,
                background_annulus_arcsec=3600.0,
            )
            self.assertNotEmpty(matches)
            sso = matches[0]

            resp = httpx.post(
                "https://mast.stsci.edu/api/v0/invoke",
                data={
                    "request": json.dumps(
                        {
                            "service": "Mast.Catalogs.Tic.Cone",
                            "params": {
                                "ra": sso.ra_deg,
                                "dec": sso.dec_deg,
                                "radius": 0.04,
                            },
                            "format": "json",
                            "pagesize": 10,
                            "page": 1,
                        }
                    )
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            tic_rows = resp.json().get("data", [])
            self.assertNotEmpty(tic_rows)
            tic_row = tic_rows[0]

            res = instrumental.check_asteroid_crossing(
                t0_btjd=epoch_btjd,
                target_tmag=float(tic_row.get("Tmag") or 14.0),
                archive_client=arch,
                ra_deg=float(tic_row["ra"]),
                dec_deg=float(tic_row["dec"]),
                duration_hours=2.0,
            )
        self.assertIn(res.status, ("FAIL", "WARN"))
        self.assertGreater(
            res.metrics["n_aperture_matches"] + res.metrics["n_background_matches"], 0
        )

    def test_real_sky_negative_control_4_exofop_beb_pixel_vet_fails(self):
        """Live ExoFOP FP BEB (TOI 1020.01 / TIC 140706664) must FAIL pixel_vet DIA."""
        with archives.ArchiveClient(timeout_sec=30.0) as arch:
            rows = arch.query_nasa_exoplanet_archive(
                "SELECT toi, tid, ra, dec, tfopwg_disp, pl_orbper, pl_tranmid, "
                "pl_trandurh, pl_trandep, st_tmag "
                "FROM toi WHERE toi = '1020.01' AND tfopwg_disp = 'FP'"
            )
        self.assertNotEmpty(rows)
        fp = rows[0]
        tic_id = int(fp["tid"])
        per = float(fp["pl_orbper"])
        t0_ref = float(fp["pl_tranmid"]) - BTJD_OFFSET
        dur_hr = float(fp["pl_trandurh"])

        srch = lk.search_targetpixelfile(f"TIC {tic_id}", mission="TESS", sector=35)
        self.assertGreater(len(srch), 0)
        tpf = srch[0].download(quality_bitmask=0)
        t = np.asarray(tpf.time.value, dtype=float)
        t_mid = float(np.median(t))
        t0_sec = t0_ref + round((t_mid - t0_ref) / per) * per
        tx, ty = tpf.wcs.world_to_pixel_values(tpf.ra, tpf.dec)

        res = pixel_vet.compute_difference_image_centroid(
            flux_cube=np.asarray(tpf.flux.value, dtype=float),
            time_btjd=t,
            t0_btjd=t0_sec,
            duration_hours=dur_hr,
            target_col=float(tx),
            target_row=float(ty),
            quality=np.asarray(tpf.quality, dtype=np.int64),
        )
        self.assertEqual(res.status, "FAIL")
        self.assertGreaterEqual(res.metrics["centroid_offset_sigma"], 3.0)

    def test_real_sky_negative_control_5_tess_eb_novelty_and_physics_fail(self):
        """Live VizieR Prsa et al. (2022) TESS EB (TIC 30313682) fails novelty & physics."""
        root = Path(self.create_tempdir().full_path)
        with archives.ArchiveClient(timeout_sec=20.0) as arch:
            eb_rows = arch.query_vizier_cone(
                archives.VIZIER_CATALOGS["tess_eb_prsa2022"],
                ra_deg=74.1906258,
                dec_deg=-66.8909272,
                radius_arcsec=15.0,
            )
            self.assertNotEmpty(eb_rows)
            eb = eb_rows[0]
            nov = novelty.check_novelty_extended(
                tic_id=int(eb["TIC"]),
                ra_deg=float(eb["RAJ2000"]),
                dec_deg=float(eb["DEJ2000"]),
                archive_client=arch,
                vizier_rows_by_catalog={"tess_eb_prsa2022": eb_rows},
            )
        self.assertEqual(nov.status, "FAIL")
        self.assertEqual(nov.metrics["novelty_status"], "KNOWN_EB")

        # Fetch real TESS Sector 1 light curve for TIC 30313682 and run physics morphology fit
        with db.ExoMonoDB(root / "eb.db") as store:
            cache = cache_manager.TieredCacheManager(root / "cache", store)
            lcs = tess.TessClient(cache=cache).fetch_lightcurves(
                tic_id=30313682, authors=("SPOC", "TESS-SPOC", "QLP"), sectors=[1]
            )
        self.assertNotEmpty(lcs)
        lc = lcs[0]
        t = np.asarray(lc.time_btjd, dtype=float)
        f = np.asarray(lc.flux, dtype=float)
        fe = np.asarray(lc.flux_err, dtype=float)
        q = np.asarray(lc.quality, dtype=np.int64)
        good = tess.quality_good_mask(q) & np.isfinite(t) & np.isfinite(f) & np.isfinite(fe)
        t, f, fe = t[good], f[good], fe[good]
        med = float(np.median(f))
        f, fe = f / med, fe / med

        per = float(eb["Per"])
        bjd0 = float(eb["BJD0"])
        # Find an observed eclipse epoch inside Sector 1
        k_start = math.ceil((float(t.min()) + 0.5 - bjd0) / per)
        k_end = math.floor((float(t.max()) - 0.5 - bjd0) / per)
        t0_sec = None
        for k_cyc in range(k_start, k_end + 1):
            cand = bjd0 + k_cyc * per
            if np.sum(np.abs(t - cand) < 0.2) >= 5:
                t0_sec = cand
                break
        self.assertIsNotNone(t0_sec)

        dur_hr = max(2.0, float(eb.get("Wp-pf") or 0.01) * per * 24.0)
        depth_ppm = float(eb.get("Dp-pf") or 0.157) * 1e6
        morph = physics.fit_transit_morphology(
            time_btjd=t,
            flux=f,
            flux_err=fe,
            t0_init=float(t0_sec),
            duration_init_hr=dur_hr,
            depth_init_ppm=depth_ppm,
            host_radius_rsun=1.0,
            is_monotransit=True,
        )
        self.assertEqual(morph.status, "FAIL")
        self.assertGreater(morph.metrics["rp_rjup"], 2.0)


if __name__ == "__main__":
    absltest.main()
