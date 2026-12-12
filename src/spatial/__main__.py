"""CLI entrypoint for Module 3 localhost spatial mapping workspace (`python -m src.spatial`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.persistence import InvestigationWorkspace
from src.spatial.web_server import SpatialPrototypeServer, SpatialWorkspaceServer


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.spatial",
        description="Module 3 — OpenCV Planar Spatial Mapping Localhost Workspace",
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=Path("workspace"),
        help="Path to InvestigationWorkspace directory (default: workspace)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Localhost port on 127.0.0.1 (default: 8765)",
    )
    parser.add_argument(
        "--actor",
        type=str,
        default="investigator",
        help="Default investigator actor identifier (default: investigator)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Launch the Phase S2 in-memory synthetic demo prototype instead of the persistent SQLite workspace",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.demo:
        srv = SpatialPrototypeServer(host="127.0.0.1", port=args.port)
        print(f"Module 3 S2 Demo Prototype listening on {srv.base_url} (Ctrl+C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.stop()
        return 0

    with InvestigationWorkspace(args.workspace_dir) as ws:
        srv = SpatialWorkspaceServer(ws, host="127.0.0.1", port=args.port, actor=args.actor)
        print(f"Module 3 S7 Spatial Workspace listening on {srv.base_url} (Ctrl+C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
