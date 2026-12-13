"""Command line: `openscan2bim serve` (web app) or `openscan2bim run <scan> [--ifc design.ifc]` (headless)."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(prog="openscan2bim")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="start the web app")
    s.add_argument("--no-browser", action="store_true")
    r = sub.add_parser("run", help="run the full scan-to-BIM pipeline without the assistant")
    r.add_argument("scan")
    r.add_argument("--title", default=None)
    r.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    if args.cmd == "run":
        from openscan2bim import pipeline
        from openscan2bim.workspace import create_project

        scan = Path(args.scan)
        p = create_project(args.title or scan.stem)
        p.add_input(scan, "pointcloud", copy=False)
        out = pipeline.run_full(p, args.checkpoint, progress=lambda m: print("  ", m))
        for k, v in out.items():
            print(f"{k}: {v}")
        print(f"\nOutputs in {p.dir}")
        return

    import uvicorn

    from openscan2bim.config import get_settings

    st = get_settings()
    if not getattr(args, "no_browser", False):
        webbrowser.open(f"http://{st.host}:{st.port}")
    uvicorn.run("openscan2bim.api.app:app", host=st.host, port=st.port, log_level="info")


if __name__ == "__main__":
    main()
