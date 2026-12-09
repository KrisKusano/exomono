"""Offline unit tests for `exomono.report.preregister`."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from absl.testing import absltest
import httpx

from exomono.report.preregister import (
    build_preregistration_manifest,
    compute_manifest_sha256,
    create_signed_git_tag,
    export_zenodo_deposition,
    persist_preregistration,
    submit_opentimestamps,
    verify_manifest_sha256,
)
from exomono.storage import db


class PreregisterTest(absltest.TestCase):
    def test_manifest_canonical_sha256_reproducibility_and_tamper_detection(self):
        m1 = build_preregistration_manifest(
            candidate_id="cand_alpha",
            tic_id=298663873,
            gaia_dr4_source_id=1412260725797761536,
            t0_btjd=1978.12,
            duration_hours=24.0,
            depth_ppm=4200.0,
            period_p16_days=220.0,
            period_p50_days=260.8,
            period_p84_days=315.0,
            git_commit="abc1234",
            config_hash="cfg999",
            created_utc="2026-12-09T00:00:00+00:00",
        )
        m2 = build_preregistration_manifest(
            candidate_id="cand_alpha",
            tic_id=298663873,
            gaia_dr4_source_id=1412260725797761536,
            t0_btjd=1978.12,
            duration_hours=24.0,
            depth_ppm=4200.0,
            period_p16_days=220.0,
            period_p50_days=260.8,
            period_p84_days=315.0,
            git_commit="abc1234",
            config_hash="cfg999",
            created_utc="2026-12-09T00:00:00+00:00",
        )
        self.assertEqual(len(m1.sha256), 64)
        self.assertEqual(m1.sha256, m2.sha256)
        self.assertTrue(verify_manifest_sha256(m1))
        self.assertIn("2100 ppm", m1.falsification_criterion)
        self.assertIn("5.0 sigma", m1.falsification_criterion)

        # Mutating any scientific prediction breaks SHA-256 verification
        tampered = m1.model_copy(update={"depth_ppm": 9999.0})
        self.assertFalse(verify_manifest_sha256(tampered))
        self.assertNotEqual(compute_manifest_sha256(tampered), m1.sha256)

    def test_timestamp_hooks_git_fallback_ots_zenodo_and_fk_safe_db(self):
        tmpdir = Path(self.create_tempdir().full_path)
        manifest = build_preregistration_manifest(
            candidate_id="cand_beta",
            tic_id=555666,
            t0_btjd=2100.5,
            duration_hours=18.0,
            depth_ppm=3000.0,
            period_p16_days=140.0,
            period_p50_days=180.0,
            period_p84_days=230.0,
            created_utc="2026-12-09T00:00:00+00:00",
        )

        # 1. Git tag GPG-unavailable fallback
        calls: list[list[str]] = []

        def fake_runner(cmd, **kwargs):
            calls.append(list(cmd))
            if "-s" in cmd:
                return subprocess.CompletedProcess(cmd, 128, "", "gpg: signing failed")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        mode, ok = create_signed_git_tag("prereg-cand_beta", "test", runner=fake_runner)
        self.assertEqual(mode, "annotated")
        self.assertTrue(ok)
        self.assertEqual(len(calls), 2)

        # 2. OpenTimestamps submission mock
        def ots_handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(len(request.content), 32)
            return httpx.Response(200, content=b"\x00OpenTimestamps\x00MOCK")

        with httpx.Client(transport=httpx.MockTransport(ots_handler)) as client:
            ots_bytes = submit_opentimestamps(manifest.sha256, http_client=client)
        self.assertTrue(ots_bytes.startswith(b"\x00OpenTimestamps"))

        # 3. Zenodo export + optional REST upload mock
        def zenodo_handler(request: httpx.Request) -> httpx.Response:
            self.assertIn("Bearer secret-tok", request.headers["Authorization"])
            return httpx.Response(
                201,
                json={"id": 4242, "links": {"html": "https://sandbox.zenodo.org/deposit/4242"}},
            )

        with httpx.Client(transport=httpx.MockTransport(zenodo_handler)) as client:
            meta_path, info = export_zenodo_deposition(
                manifest,
                tmpdir,
                zenodo_token="secret-tok",
                http_client=client,
            )
        self.assertTrue(meta_path.exists())
        meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertIn(manifest.sha256, meta_json["metadata"]["notes"])
        self.assertTrue(info["uploaded"])
        self.assertEqual(info["deposition_id"], 4242)

        # 4. FK-safe DB persistence into fresh ExoMonoDB
        db_path = tmpdir / "exomono.sqlite"
        with db.ExoMonoDB(db_path) as store:
            persist_preregistration(store, manifest, sector=15, ra_deg=100.0, dec_deg=-20.0)
            row = store.connection.execute(
                "SELECT reviewer_role, disposition, preregistration_sha256 FROM agent_reviews WHERE candidate_id = ?",
                ("cand_beta",),
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row["reviewer_role"], "preregister")
            self.assertEqual(row["disposition"], "PREREGISTERED")
            self.assertEqual(row["preregistration_sha256"], manifest.sha256)


if __name__ == "__main__":
    absltest.main()
