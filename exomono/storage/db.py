"""SQLite metadata store for ExoMono targets, runs, candidates, and audits."""

from __future__ import annotations

import datetime
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class TargetRecord(BaseModel):
    """Cached host-star metadata linking TESS (TIC) and Gaia DR4."""

    tic_id: int
    gaia_dr4_source_id: int | None = None
    ra_deg: float
    dec_deg: float
    tmag: float | None = None
    gmag: float | None = None
    radius_rsun: float | None = None
    mass_msun: float | None = None
    teff_k: float | None = None
    rho_star_cgs: float | None = None
    ruwe: float | None = None
    sectors_observed: list[int] = Field(default_factory=list)


class CandidateRecord(BaseModel):
    """A single-transit or duotransit candidate detected by Mode A or Mode B."""

    candidate_id: str
    run_id: str
    tic_id: int
    discovery_mode: str  # "mode_a_gaia" | "mode_b_blind"
    t0_btjd: float
    duration_hours: float
    depth_ppm: float
    snr: float
    sector: int
    status: str = "NEW"  # "NEW" | "VETTED" | "REJECTED" | "CANDIDATE"


class VettingResultRecord(BaseModel):
    """Output of one deterministic vetting check on a candidate."""

    candidate_id: str
    check_name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    score: float | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    explanation: str = ""


class AgentReviewRecord(BaseModel):
    """Structured Proposer/Skeptic audit and pre-registration hash."""

    candidate_id: str
    reviewer_role: str  # "proposer" | "skeptic" | "human"
    disposition: str  # "REJECT" | "HOLD_NEED_DATA" | "CANDIDATE_FOR_HUMAN_REVIEW"
    payload: dict[str, Any] = Field(default_factory=dict)
    preregistration_sha256: str | None = None


_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS targets (
    tic_id INTEGER PRIMARY KEY,
    gaia_dr4_source_id INTEGER,
    ra_deg REAL NOT NULL,
    dec_deg REAL NOT NULL,
    tmag REAL,
    gmag REAL,
    radius_rsun REAL,
    mass_msun REAL,
    teff_k REAL,
    rho_star_cgs REAL,
    ruwe REAL,
    sectors_observed_json TEXT NOT NULL DEFAULT '[]',
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    git_commit TEXT,
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    tic_id INTEGER NOT NULL REFERENCES targets(tic_id),
    discovery_mode TEXT NOT NULL,
    t0_btjd REAL NOT NULL,
    duration_hours REAL NOT NULL,
    depth_ppm REAL NOT NULL,
    snr REAL NOT NULL,
    sector INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'NEW',
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vetting_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
    check_name TEXT NOT NULL,
    status TEXT NOT NULL,
    score REAL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    explanation TEXT NOT NULL DEFAULT '',
    created_utc TEXT NOT NULL,
    UNIQUE(candidate_id, check_name)
);

CREATE TABLE IF NOT EXISTS agent_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
    reviewer_role TEXT NOT NULL,
    disposition TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    preregistration_sha256 TEXT,
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cache_entries (
    cache_key TEXT PRIMARY KEY,
    rel_path TEXT NOT NULL,
    tier INTEGER NOT NULL CHECK(tier IN (1, 2)),
    size_bytes INTEGER NOT NULL,
    last_accessed_utc TEXT NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cache_tier_lru
    ON cache_entries(tier, last_accessed_utc);
"""


class ExoMonoDB:
    """Thin, deterministic SQLite repository for ExoMono campaign state."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self._db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> ExoMonoDB:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def upsert_target(self, target: TargetRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO targets (
                    tic_id, gaia_dr4_source_id, ra_deg, dec_deg, tmag, gmag,
                    radius_rsun, mass_msun, teff_k, rho_star_cgs, ruwe,
                    sectors_observed_json, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tic_id) DO UPDATE SET
                    gaia_dr4_source_id=excluded.gaia_dr4_source_id,
                    ra_deg=excluded.ra_deg,
                    dec_deg=excluded.dec_deg,
                    tmag=excluded.tmag,
                    gmag=excluded.gmag,
                    radius_rsun=excluded.radius_rsun,
                    mass_msun=excluded.mass_msun,
                    teff_k=excluded.teff_k,
                    rho_star_cgs=excluded.rho_star_cgs,
                    ruwe=excluded.ruwe,
                    sectors_observed_json=excluded.sectors_observed_json,
                    updated_utc=excluded.updated_utc
                """,
                (
                    target.tic_id,
                    target.gaia_dr4_source_id,
                    target.ra_deg,
                    target.dec_deg,
                    target.tmag,
                    target.gmag,
                    target.radius_rsun,
                    target.mass_msun,
                    target.teff_k,
                    target.rho_star_cgs,
                    target.ruwe,
                    json.dumps(target.sectors_observed),
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()

    def get_target(self, tic_id: int) -> TargetRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM targets WHERE tic_id = ?", (tic_id,)
            ).fetchone()
        if row is None:
            return None
        return TargetRecord(
            tic_id=row["tic_id"],
            gaia_dr4_source_id=row["gaia_dr4_source_id"],
            ra_deg=row["ra_deg"],
            dec_deg=row["dec_deg"],
            tmag=row["tmag"],
            gmag=row["gmag"],
            radius_rsun=row["radius_rsun"],
            mass_msun=row["mass_msun"],
            teff_k=row["teff_k"],
            rho_star_cgs=row["rho_star_cgs"],
            ruwe=row["ruwe"],
            sectors_observed=json.loads(row["sectors_observed_json"]),
        )

    def create_run(
        self,
        run_id: str,
        mode: str,
        config_hash: str,
        git_commit: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO runs (run_id, mode, config_hash, git_commit, created_utc)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, mode, config_hash, git_commit, _utc_now_iso()),
            )
            self._conn.commit()

    def insert_candidate(self, candidate: CandidateRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO candidates (
                    candidate_id, run_id, tic_id, discovery_mode,
                    t0_btjd, duration_hours, depth_ppm, snr, sector, status,
                    created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate.candidate_id,
                    candidate.run_id,
                    candidate.tic_id,
                    candidate.discovery_mode,
                    candidate.t0_btjd,
                    candidate.duration_hours,
                    candidate.depth_ppm,
                    candidate.snr,
                    candidate.sector,
                    candidate.status,
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()

    def list_candidates(self, status: str | None = None) -> list[CandidateRecord]:
        with self._lock:
            if status is None:
                rows = self._conn.execute(
                    "SELECT * FROM candidates ORDER BY snr DESC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM candidates WHERE status = ? ORDER BY snr DESC",
                    (status,),
                ).fetchall()
        return [
            CandidateRecord(
                candidate_id=r["candidate_id"],
                run_id=r["run_id"],
                tic_id=r["tic_id"],
                discovery_mode=r["discovery_mode"],
                t0_btjd=r["t0_btjd"],
                duration_hours=r["duration_hours"],
                depth_ppm=r["depth_ppm"],
                snr=r["snr"],
                sector=r["sector"],
                status=r["status"],
            )
            for r in rows
        ]

    def record_vetting_result(self, result: VettingResultRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO vetting_results (
                    candidate_id, check_name, status, score, metrics_json,
                    explanation, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(candidate_id, check_name) DO UPDATE SET
                    status=excluded.status,
                    score=excluded.score,
                    metrics_json=excluded.metrics_json,
                    explanation=excluded.explanation,
                    created_utc=excluded.created_utc
                """,
                (
                    result.candidate_id,
                    result.check_name,
                    result.status,
                    result.score,
                    json.dumps(result.metrics, sort_keys=True),
                    result.explanation,
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()

    def get_vetting_results(self, candidate_id: str) -> list[VettingResultRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM vetting_results WHERE candidate_id = ? ORDER BY check_name",
                (candidate_id,),
            ).fetchall()
        return [
            VettingResultRecord(
                candidate_id=r["candidate_id"],
                check_name=r["check_name"],
                status=r["status"],
                score=r["score"],
                metrics=json.loads(r["metrics_json"]),
                explanation=r["explanation"],
            )
            for r in rows
        ]

    def record_agent_review(self, review: AgentReviewRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agent_reviews (
                    candidate_id, reviewer_role, disposition, payload_json,
                    preregistration_sha256, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    review.candidate_id,
                    review.reviewer_role,
                    review.disposition,
                    json.dumps(review.payload, sort_keys=True),
                    review.preregistration_sha256,
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()
