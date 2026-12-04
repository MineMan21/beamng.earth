"""Paths, defaults and the local secrets of the facade engine (docs/facade-engine/phase0-report.md)."""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]                       # the repository
SERVER = ROOT / "server"
ENGINE_VERSION = 1                          # in the cache paths and every facade's imagery version


def load_dotenv(path=ROOT / ".env"):
    """KEY=VALUE lines of the repository's git-ignored .env into os.environ (values already set win). Values may be
    quoted; nothing is printed."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        os.environ.setdefault(k, v)


def default_cache_dir():
    """The server's cache folder (~/.cache/beamng-earth, BNGE_CACHE_DIR) / facades / v<ENGINE_VERSION>."""
    base = os.environ.get("BNGE_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "beamng-earth")
    return Path(base)


def load_area(name_or_path):
    """A test area JSON (test_area*.json in this package, or a path)."""
    p = Path(name_or_path)
    if not p.exists():
        p = PKG / (name_or_path if name_or_path.endswith(".json") else f"test_area_{name_or_path}.json")
    return json.loads(p.read_text())


@dataclass
class Settings:
    texel_m: float = 0.04               # stored texel size cap (4 cm/px; the photos rarely support finer)
    min_dist_m: float = 5.0             # a camera this close to a wall or closer is skipped (too oblique / partial)
    max_dist_m: float = 60.0
    max_angle_deg: float = 70.0         # viewing angle off the wall's normal at most (a candidate view)
    # the quality gate (Phase 3, pipeline._gate): a wall is shown only when ...
    gate_angle_deg: float = 55.0        # ... its best view is at most this oblique,
    gate_texel_m: float = 0.08          # ... that view resolves at least this at the wall,
    gate_agreement: float = 0.05        # ... its views do not plainly contradict each other (when 3+ pairs compare:
                                        #     agreement tracks texture, not quality: plain walls never agree),
    gate_sky_top: float = 0.8           # ... and its top band is not nearly all sky (drawn far taller than it is;
                                        #     a sky band over a facade fills with its own colours)
    compose_max_angle_deg: float = 60.0  # views more oblique than this are not laid on the texture
    gate_detail: float = 3.5            # ... and it is not both this low on fine detail (compose.detail) ...
    gate_detail_seen: float = 0.8       # ... and under this much seen: a smear of fill (plain walls are seen whole)
    min_wall_len_m: float = 2.0         # shorter walls are left procedural
    min_valid_share: float = 0.65       # a wall's texture with less valid (unmasked, seen) area falls back
    max_candidates: int = 6             # images rectified per wall (best scored first)
    thumb: int = 2048                   # Mapillary thumbnail width downloaded
    persp_fov_deg: float = 90.0         # a panorama's virtual view (debug crops only; walls are rectified directly)
    refine: bool = True
    segment: bool = True
    roofs: bool = True
    roof_texel_m: float = 0.3
    workers: int = 2                    # image workers (each ~1.3 GB with the segmentation model)
    extra: dict = field(default_factory=dict)
