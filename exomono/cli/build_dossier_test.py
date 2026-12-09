"""Offline unit tests for `exomono.cli.build_dossier`."""

from __future__ import annotations

import json
from pathlib import Path

from absl.testing import absltest
from PIL import Image

from exomono.cli import build_dossier
from exomono.storage import db
from exomono.vet.schema import CheckResult


class BuildDossierCliTest(absltest.TestCase):
    def test_build_dossier_from_db_and_from_vet_json(self):
        tmpdir = Path(self.create_tempdir().full_path)
        db_path = tmpdir / "exomono.sqlite"

        # 1. Reconstruct from ExoMonoDB
        with db.ExoMonoDB(db_path) as store:
            store.upsert_target(
                db.TargetRecord(
                    tic_id=298663873,
                    gaia_dr4_source_id=1412260725797761536,
                    ra_deg=292.167,
                    dec_deg=53.487,
                    teff_k=5700.0,
                    radius_rsun=1.5,
                    mass_msun=1.1,
                )
            )
            store.create_run("r1", "mode_b_blind", "cfg1")
            store.insert_candidate(
                db.CandidateRecord(
                    candidate_id="toi2180b_test",
                    run_id="r1",
                    tic_id=298663873,
                    discovery_mode="mode_b_blind",
                    t0_btjd=1978.12,
                    duration_hours=24.0,
                    depth_ppm=4200.0,
                    snr=22.0,
                    sector=20,
                )
            )
            store.record_vetting_result(
                db.VettingResultRecord(
                    candidate_id="toi2180b_test",
                    check_name="period_posterior_window",
                    status="PASS",
                    score=1.0,
                    metrics={"period_p16_days": 220.0, "period_p50_days": 260.8, "period_p84_days": 310.0},
                    explanation="Single-transit period posterior.",
                )
            )
            loaded = build_dossier.load_dossier_data_from_db(store, "toi2180b_test")

        self.assertIsNotNone(loaded)
        assert loaded is not None
        out_dir = tmpdir / "dossiers"
        summary = build_dossier.build_dossier_bundle(loaded, out_dir, update_index=True)

        self.assertTrue(Path(summary["html_path"]).exists())
        self.assertTrue(Path(summary["markdown_path"]).exists())
        self.assertTrue(Path(summary["exofop_path"]).exists())
        self.assertTrue(Path(summary["rnaas_path"]).exists())
        self.assertTrue(Path(summary["index_path"]).exists())
        with Image.open(summary["png_path"]) as im:
            self.assertGreater(im.size[0], 1000)

        # 2. Load from vet_candidate JSON payload
        vet_json = tmpdir / "vet_out.json"
        vet_json.write_text(
            json.dumps(
                {
                    "candidate_id": "cand_json",
                    "tic_id": 123456,
                    "sector": 14,
                    "aggregate_status": "WARN",
                    "period_p16_days": 150.0,
                    "period_p50_days": 200.0,
                    "period_p84_days": 270.0,
                    "checks": [
                        CheckResult(
                            name="transit_fit_morphology",
                            status="PASS",
                            score=0.95,
                            metrics={
                                "t0_btjd": 1750.5,
                                "duration_hours": 16.0,
                                "depth_ppm": 3100.0,
                            },
                            explanation="Good transit.",
                        ).model_dump(mode="json")
                    ],
                }
            ),
            encoding="utf-8",
        )
        parsed = build_dossier._dossier_from_json_file(vet_json)
        self.assertEqual(parsed.candidate_id, "cand_json")
        self.assertAlmostEqual(parsed.t0_btjd, 1750.5)
        self.assertAlmostEqual(parsed.period_p50_days or 0.0, 200.0)


if __name__ == "__main__":
    absltest.main()
