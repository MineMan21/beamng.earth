"""The facade engine's command line (run from tools/):

python -m facade_engine build   --area cherry_street | --bbox minlon,minlat,maxlon,maxlat --out out/cherry
python -m facade_engine prebake --area tulsa_cherry_street [--out out/cherry]   (the server's cache, cells marked done)
python -m facade_engine worker  [--once]                       (the server's queue; earthd starts it on its own)
python -m facade_engine pack export --bbox ... --out pack.tar.gz | pack import pack.tar.gz
python -m facade_engine prune   [--cap-gb 10]
python -m facade_engine server-check --area cherry_street --out out/check   (the server's own tiles, read back)
python -m facade_engine serve   out/cherry                     (the preview: http://127.0.0.1:8765/)
"""
import argparse
import functools
import http.server
import json
import logging
import sys

from .config import Settings, load_area


def _area_args(p, required=True):
    g = p.add_mutually_exclusive_group(required=required)
    g.add_argument("--bbox", help="minlon,minlat,maxlon,maxlat (WGS84)")
    g.add_argument("--area", help="a test area: tools/facade_engine/test_area_<name>.json, or a path")


def _area(a):
    if a.area:
        return load_area(a.area)
    w, s_, e, n = (float(v) for v in a.bbox.split(","))
    return {"name": f"bbox_{w:.5f}_{s_:.5f}_{e:.5f}_{n:.5f}", "bbox": [w, s_, e, n],
            "center": {"lat": (s_ + n) / 2, "lon": (w + e) / 2}}


def _run_args(p):
    p.add_argument("--cache-dir", help="the server's cache folder (default ~/.cache/beamng-earth)")
    p.add_argument("--texel-cm", type=float, default=None, help="texel size cap in cm (default 4, or BNE_FACADE_TEXEL_CM)")
    p.add_argument("--max-dist", type=float, default=60.0)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--pano-thumb", default="original", help="panorama download: original or 2048")
    p.add_argument("--no-refine", action="store_true")
    p.add_argument("--no-segment", action="store_true")
    p.add_argument("--no-roofs", action="store_true")
    p.add_argument("--keep-views", action="store_true", help="keep the per-image rectified views (debugging)")
    p.add_argument("-v", "--verbose", action="store_true")


def _cfg(a):
    from .service import settings_from_env
    cfg = settings_from_env(Settings(max_dist_m=a.max_dist, refine=not a.no_refine, segment=not a.no_segment,
                                     roofs=not a.no_roofs))
    if a.texel_cm:
        cfg.texel_m = a.texel_cm / 100.0
    if a.workers:
        cfg.workers = a.workers
    cfg.extra.update(pano_thumb=a.pano_thumb if a.pano_thumb == "original" else int(a.pano_thumb),
                     keep_views=a.keep_views)
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(prog="facade_engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="facade textures, coverage report and preview for an area")
    _area_args(b)
    b.add_argument("--out", required=True)
    _run_args(b)
    pb = sub.add_parser("prebake", help="an area's facades into the server's cache ahead of time")
    _area_args(pb)
    pb.add_argument("--out", help="also write the preview and reports here")
    _run_args(pb)
    w = sub.add_parser("worker", help="process the cells the world server asks for")
    w.add_argument("--cache-dir")
    w.add_argument("--workers", type=int, default=1)
    w.add_argument("--once", action="store_true", help="exit when the queue is empty")
    w.add_argument("-v", "--verbose", action="store_true")
    pk = sub.add_parser("pack", help="export or import a facade pack")
    pk.add_argument("action", choices=("export", "import"))
    pk.add_argument("path", nargs="?", help="import: the pack file")
    _area_args(pk, required=False)
    pk.add_argument("--out", help="export: the pack file to write")
    pk.add_argument("--cache-dir")
    pk.add_argument("-v", "--verbose", action="store_true")
    pr = sub.add_parser("prune", help="hold the facade cache under its cap")
    pr.add_argument("--cache-dir")
    pr.add_argument("--cap-gb", type=float, default=None)
    pr.add_argument("-v", "--verbose", action="store_true")
    sc = sub.add_parser("server-check", help="the world server's tiles with photo facades, written and read back")
    _area_args(sc)
    sc.add_argument("--out", required=True)
    sc.add_argument("--cache-dir")
    sc.add_argument("-v", "--verbose", action="store_true")
    s = sub.add_parser("serve", help="serve a build's preview")
    s.add_argument("dir")
    s.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=a.dir)
        print(f"http://127.0.0.1:{a.port}/")
        http.server.ThreadingHTTPServer(("127.0.0.1", a.port), h).serve_forever()
        return 0

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("earthd", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    from . import service
    if a.cmd == "build":
        from .pipeline import Run
        cov = Run(_area(a), a.out, _cfg(a), a.cache_dir).build()
        print(json.dumps(cov, indent=1))
    elif a.cmd == "prebake":
        cov = service.prebake(_area(a), a.out, _cfg(a), a.cache_dir)
        print(json.dumps(cov, indent=1))
    elif a.cmd == "worker":
        service.worker(a.cache_dir, workers=a.workers, once=a.once)
    elif a.cmd == "pack":
        if a.action == "export":
            if not (a.bbox or a.area) or not a.out:
                ap.error("pack export needs --bbox or --area and --out")
            service.export_pack(_area(a)["bbox"], a.out, a.cache_dir)
        else:
            if not a.path:
                ap.error("pack import needs the pack's path")
            service.import_pack(a.path, a.cache_dir)
    elif a.cmd == "server-check":
        from .servercheck import check
        print(json.dumps(check(_area(a), a.out, a.cache_dir), indent=1))
    elif a.cmd == "prune":
        freed = service.prune(a.cache_dir, a.cap_gb * 1e9 if a.cap_gb else None)
        print(f"freed {freed / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
