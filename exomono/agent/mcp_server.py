"""Pure-Python newline-delimited JSON-RPC 2.0 stdio MCP server for ExoMono."""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, TextIO

import numpy as np

from exomono import config
from exomono.agent.protocol import SkepticPacket
from exomono.agent.skeptic import run_skeptic_review
from exomono.detect import astrometry_predict as ap
from exomono.detect import detrend, matched_filter
from exomono.report import dossier as dossier_mod

MCP_PROTOCOL_VERSION = "2024-11-05"

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]


def _tool_predict_gaia_windows(args: dict[str, Any]) -> dict[str, Any]:
    orbit = ap.GaiaAstrometricOrbit.model_validate(args["orbit"])
    n_draws = int(args.get("n_mc_draws", 10_000))
    pred = ap.predict_transit_windows(
        orbit=orbit,
        n_mc_draws=n_draws,
        host_mass_msun=float(args.get("host_mass_msun", 1.0)),
        host_radius_rsun=float(args.get("host_radius_rsun", 1.0)),
    )
    return pred.model_dump(mode="json")


def _tool_scan_tess_lightcurve(args: dict[str, Any]) -> dict[str, Any]:
    time_btjd = np.asarray(args["time_btjd"], dtype=float)
    flux = np.asarray(args["flux"], dtype=float)
    flux_err = (
        np.asarray(args["flux_err"], dtype=float)
        if args.get("flux_err") is not None
        else None
    )
    cfg = config.PipelineConfig()
    det = detrend.detrend_lightcurve(time_btjd, flux, cfg=cfg.detrend)
    cands = matched_filter.scan_single_transits(
        time_btjd=det.time_btjd,
        detrended_flux=det.detrended_flux,
        flux_err=flux_err,
        tic_id=int(args.get("tic_id", 0)),
        sector=int(args.get("sector", 0)),
        min_snr=float(args.get("min_snr", cfg.matched_filter.min_snr_blind)),
        cfg=cfg.matched_filter,
    )
    return {
        "n_candidates": len(cands),
        "candidates": [c.model_dump(mode="json") for c in cands],
    }


def _tool_vet_candidate(args: dict[str, Any]) -> dict[str, Any]:
    from exomono.cli.vet_candidate import run_vetting_gauntlet
    from exomono.vet.schema import aggregate_status

    results, post = run_vetting_gauntlet(
        tic_id=int(args["tic_id"]),
        t0_btjd=float(args["t0_btjd"]),
        duration_hours=float(args["duration_hours"]),
        depth_ppm=float(args["depth_ppm"]),
        sector=int(args.get("sector", 0)),
        ra_deg=float(args.get("ra_deg", 0.0)),
        dec_deg=float(args.get("dec_deg", 0.0)),
        host_radius_rsun=float(args.get("host_radius_rsun", 1.0)),
        host_mass_msun=float(args.get("host_mass_msun", 1.0)),
        host_logg=float(args.get("host_logg", 4.4)),
        vizier_rows_by_catalog={} if args.get("offline", True) else None,
        allow_evolved=bool(args.get("allow_evolved", False)),
    )
    return {
        "aggregate_status": aggregate_status(results),
        "period_p16_days": post.p16_days,
        "period_p50_days": post.p50_days,
        "period_p84_days": post.p84_days,
        "checks": [r.model_dump(mode="json") for r in results],
    }


def _tool_build_dossier(args: dict[str, Any]) -> dict[str, Any]:
    from exomono.cli.build_dossier import build_dossier_bundle

    dossier_obj = dossier_mod.DossierData.model_validate(args["dossier"])
    return build_dossier_bundle(
        dossier=dossier_obj,
        output_dir=str(args.get("output_dir", "artifacts/dossiers")),
        update_index=bool(args.get("update_index", True)),
    )


def _tool_run_skeptic_audit(args: dict[str, Any]) -> dict[str, Any]:
    packet = SkepticPacket.model_validate(args["packet"])
    verdict = run_skeptic_review(packet=packet)
    return verdict.model_dump(mode="json")


def _tool_preregister_candidate(args: dict[str, Any]) -> dict[str, Any]:
    from exomono.cli.preregister import execute_preregistration

    cfg = config.PipelineConfig(
        cache_dir=args.get("cache_dir", "cache"),
    )
    return execute_preregistration(
        candidate_id=str(args["candidate_id"]),
        tic_id=int(args["tic_id"]),
        t0_btjd=float(args["t0_btjd"]),
        duration_hours=float(args["duration_hours"]),
        depth_ppm=float(args["depth_ppm"]),
        period_p16_days=float(args.get("period_p16_days", 100.0)),
        period_p50_days=float(args.get("period_p50_days", 250.0)),
        period_p84_days=float(args.get("period_p84_days", 500.0)),
        output_dir=str(args.get("output_dir", "artifacts/preregistrations")),
        cfg=cfg,
        export_zenodo=bool(args.get("export_zenodo", True)),
    )


TOOL_SPECS: dict[str, dict[str, Any]] = {
    "predict_gaia_windows": {
        "description": "Predict TESS conjunction transit windows via Monte Carlo draws from a Gaia DR4 astrometric orbit.",
        "inputSchema": {
            "type": "object",
            "required": ["orbit"],
            "properties": {
                "orbit": {"type": "object"},
                "n_mc_draws": {"type": "integer", "default": 10000},
                "host_mass_msun": {"type": "number", "default": 1.0},
                "host_radius_rsun": {"type": "number", "default": 1.0},
            },
        },
        "handler": _tool_predict_gaia_windows,
    },
    "scan_tess_lightcurve": {
        "description": "Detrend a TESS light curve and run the multi-scale single-transit matched filter.",
        "inputSchema": {
            "type": "object",
            "required": ["time_btjd", "flux"],
            "properties": {
                "time_btjd": {"type": "array", "items": {"type": "number"}},
                "flux": {"type": "array", "items": {"type": "number"}},
                "flux_err": {"type": "array", "items": {"type": "number"}},
                "tic_id": {"type": "integer", "default": 0},
                "sector": {"type": "integer", "default": 0},
                "min_snr": {"type": "number"},
            },
        },
        "handler": _tool_scan_tess_lightcurve,
    },
    "vet_candidate": {
        "description": "Execute the Phase 3a + 3b deterministic vetting gauntlet on a candidate transit.",
        "inputSchema": {
            "type": "object",
            "required": ["tic_id", "t0_btjd", "duration_hours", "depth_ppm"],
            "properties": {
                "tic_id": {"type": "integer"},
                "t0_btjd": {"type": "number"},
                "duration_hours": {"type": "number"},
                "depth_ppm": {"type": "number"},
                "sector": {"type": "integer", "default": 0},
                "ra_deg": {"type": "number", "default": 0.0},
                "dec_deg": {"type": "number", "default": 0.0},
                "host_radius_rsun": {"type": "number", "default": 1.0},
                "host_mass_msun": {"type": "number", "default": 1.0},
                "host_logg": {"type": "number", "default": 4.4},
                "offline": {"type": "boolean", "default": True},
                "allow_evolved": {"type": "boolean", "default": False},
            },
        },
        "handler": _tool_vet_candidate,
    },
    "build_dossier": {
        "description": "Render 4-panel PNG, HTML/MD 1-page dossier, ExoFOP/RNAAS exports, and triage index.",
        "inputSchema": {
            "type": "object",
            "required": ["dossier"],
            "properties": {
                "dossier": {"type": "object"},
                "output_dir": {"type": "string", "default": "artifacts/dossiers"},
                "update_index": {"type": "boolean", "default": True},
            },
        },
        "handler": _tool_build_dossier,
    },
    "run_skeptic_audit": {
        "description": "Run the isolated Adversarial Skeptic audit on a blinded SkepticPacket with machine-checked citations and FAIL gating.",
        "inputSchema": {
            "type": "object",
            "required": ["packet"],
            "properties": {
                "packet": {"type": "object"},
            },
        },
        "handler": _tool_run_skeptic_audit,
    },
    "preregister_candidate": {
        "description": "Create canonical SHA-256 pre-registration manifest, Zenodo metadata, and ExoMonoDB review entry.",
        "inputSchema": {
            "type": "object",
            "required": ["candidate_id", "tic_id", "t0_btjd", "duration_hours", "depth_ppm"],
            "properties": {
                "candidate_id": {"type": "string"},
                "tic_id": {"type": "integer"},
                "t0_btjd": {"type": "number"},
                "duration_hours": {"type": "number"},
                "depth_ppm": {"type": "number"},
                "period_p16_days": {"type": "number", "default": 100.0},
                "period_p50_days": {"type": "number", "default": 250.0},
                "period_p84_days": {"type": "number", "default": 500.0},
                "output_dir": {"type": "string", "default": "artifacts/preregistrations"},
                "cache_dir": {"type": "string", "default": "cache"},
                "export_zenodo": {"type": "boolean", "default": True},
            },
        },
        "handler": _tool_preregister_candidate,
    },
}


def handle_jsonrpc_message(
    raw_line: str,
    tools: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 message line; return `None` for notifications (`id is None`)."""
    registry = tools if tools is not None else TOOL_SPECS
    try:
        req = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32700, "message": f"Parse error: {exc}"},
        }

    if not isinstance(req, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: expected JSON object."},
        }

    req_id = req.get("id")
    method = req.get("method")
    raw_params = req.get("params")

    # JSON-RPC 2.0 notification (`id` missing or None) -> MUST produce zero stdout response
    if req_id is None:
        return None

    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = raw_params
    else:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32602,
                "message": "Invalid params: expected JSON object or null.",
            },
        }

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "exomono-mcp", "version": "0.1.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        listed = [
            {
                "name": name,
                "description": spec["description"],
                "inputSchema": spec["inputSchema"],
            }
            for name, spec in registry.items()
        ]
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": listed}}

    if method == "tools/call":
        tool_name = params.get("name")
        raw_args = params.get("arguments")
        if raw_args is None:
            arguments: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            arguments = raw_args
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32602,
                    "message": "Invalid params: 'arguments' must be a JSON object or null.",
                },
            }
        if tool_name not in registry:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown tool: {tool_name!r}"},
            }
        try:
            payload = registry[tool_name]["handler"](arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
                    "isError": False,
                },
            }
        except Exception as exc:  # pylint: disable=broad-except
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def serve_stdio(
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
    tools: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdio."""
    reader = in_stream or sys.stdin
    writer = out_stream or sys.stdout
    for line in reader:
        stripped = line.strip()
        if not stripped:
            continue
        resp = handle_jsonrpc_message(stripped, tools=tools)
        if resp is not None:
            writer.write(json.dumps(resp) + "\n")
            writer.flush()


if __name__ == "__main__":
    serve_stdio()
