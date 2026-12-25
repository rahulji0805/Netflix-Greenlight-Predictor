import sys

from . import data


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        data.download()
    elif cmd == "train":
        from .pipeline import run
        run()
    elif cmd == "hook":
        from .hook import run
        run()
    elif cmd == "demo":  # made-up numbers, only to look at the website; reports/ and README stay untouched
        import tempfile
        from pathlib import Path

        from . import demo, pipeline, plots
        with tempfile.TemporaryDirectory() as tmp:
            pipeline.REPORTS = plots.REPORTS = Path(tmp) / "reports"
            demo.write(tmp, 5000)
            pipeline.run(tmp, update_readme=False, demo=True)
    elif cmd == "site":
        import functools
        from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
        print("Open http://localhost:8000 (Ctrl+C to stop)")
        SimpleHTTPRequestHandler.extensions_map[".js"] = "text/javascript"  # Windows can map it wrongly
        ThreadingHTTPServer(("127.0.0.1", 8000), functools.partial(SimpleHTTPRequestHandler, directory=data.ROOT / "docs")).serve_forever()
    else:
        raise SystemExit("usage: python -m greenlight [download | train | site | hook | demo]")


if __name__ == "__main__":
    main()
