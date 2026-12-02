"""python -m facade_engine build --bbox <minlon,minlat,maxlon,maxlat> --out out/   (run from tools/)
python -m facade_engine build --area cherry_street --out out/cherry
python -m facade_engine serve out/cherry            (the preview: http://127.0.0.1:8765/)
"""
import argparse
import functools
import http.server
import json
import logging
import sys

from .config import Settings, load_area


def main(argv=None):
    ap = argparse.ArgumentParser(prog="facade_engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="facade textures, coverage report and preview for an area")
    g = b.add_mutually_exclusive_group(required=True)
    g.add_argument("--bbox", help="minlon,minlat,maxlon,maxlat (WGS84)")
    g.add_argument("--area", help="a test area: tools/facade_engine/test_area_<name>.json, or a path")
    b.add_argument("--out", required=True)
    b.add_argument("--cache-dir", help="the server's cache folder (default ~/.cache/beamng-earth)")
    b.add_argument("--texel-cm", type=float, default=4.0, help="texel size cap in cm (default 4)")
    b.add_argument("--max-dist", type=float, default=60.0)
    b.add_argument("--workers", type=int, default=None)
    b.add_argument("--pano-thumb", default="original", help="panorama download: original or 2048")
    b.add_argument("--no-refine", action="store_true")
    b.add_argument("--no-segment", action="store_true")
    b.add_argument("--no-roofs", action="store_true")
    b.add_argument("--keep-views", action="store_true", help="keep the per-image rectified views (debugging)")
    b.add_argument("-v", "--verbose", action="store_true")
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
    if a.area:
        area = load_area(a.area)
    else:
        w, s_, e, n = (float(v) for v in a.bbox.split(","))
        area = {"name": "bbox", "bbox": [w, s_, e, n], "center": {"lat": (s_ + n) / 2, "lon": (w + e) / 2}}
    cfg = Settings(texel_m=a.texel_cm / 100.0, max_dist_m=a.max_dist, refine=not a.no_refine,
                   segment=not a.no_segment, roofs=not a.no_roofs)
    if a.workers:
        cfg.workers = a.workers
    cfg.extra.update(pano_thumb=a.pano_thumb if a.pano_thumb == "original" else int(a.pano_thumb),
                     keep_views=a.keep_views)
    from .pipeline import Run
    cov = Run(area, a.out, cfg, a.cache_dir).build()
    print(json.dumps(cov, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
