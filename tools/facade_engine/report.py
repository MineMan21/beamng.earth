"""The run's coverage report (walls textured vs fallback, why) and its skip log."""
import json
from collections import Counter, defaultdict

import numpy as np


def coverage(run):
    cfg = run.cfg
    walls = [(bi, w) for bi, b in enumerate(run.blds) for w in b.walls]
    eligible = [(bi, w) for bi, w in walls if w.length >= cfg.min_wall_len_m]
    covered = [k for k in ((bi, w.index) for bi, w in eligible) if k in run.cands]
    textured = [k for k in covered if run.results.get(k, {}).get("file")]
    reasons = Counter(s["reason"] for s in run.skips if s["what"] == "wall")
    # per building: of the buildings with any covered wall, the share of its covered walls textured
    per_b = defaultdict(lambda: [0, 0])
    for k in covered:
        per_b[k[0]][0] += 1
        per_b[k[0]][1] += bool(run.results.get(k, {}).get("file"))
    mostly = sum(1 for c, t in per_b.values() if t / c >= 0.5)
    al = [i.get("align") for i in getattr(run, "align_log", {}).values() if i.get("align")]
    kept = [a for a in al if a.get("kept")]
    sky = [r["sky_top"] for r in run.results.values() if r.get("sky_top") is not None]
    area_m2 = lambda ks: float(sum(run.blds[bi].walls[[w.index for w in run.blds[bi].walls].index(wi)].length *
                                   run.blds[bi].walls[[w.index for w in run.blds[bi].walls].index(wi)].height
                                   for bi, wi in ks))
    texel_px = sum((lambda w, t: (w.length / t) * (w.height / t))(
        run.blds[bi].walls[[w.index for w in run.blds[bi].walls].index(wi)], run.wall_texel[(bi, wi)])
        for bi, wi in textured)
    return {
        "area": run.area.get("name"), "bbox": run.area["bbox"],
        "buildings": len(run.blds),
        "buildings_with_imagery": len(per_b),
        "buildings_mostly_textured": mostly,
        "buildings_any_textured": sum(1 for c, t in per_b.values() if t),
        "walls": len(walls), "walls_eligible": len(eligible),
        "walls_with_imagery": len(covered), "walls_textured": len(textured),
        "wall_area_m2": {"eligible": round(area_m2([(bi, w.index) for bi, w in eligible])),
                         "with_imagery": round(area_m2(covered)), "textured": round(area_m2(textured))},
        "textured_share_of_covered": round(len(textured) / max(1, len(covered)), 3),
        "fallback_reasons": dict(reasons),
        "images": {"posed": len(run.cams), "used": len(getattr(run, "align_log", {}))},
        "alignment": {"refined": len(al), "kept": len(kept),
                      "median_error_px_before": round(float(np.median([a["before_px"] for a in al])), 2) if al else None,
                      "median_error_px_after": round(float(np.median([a["after_px"] for a in al])), 2) if al else None,
                      "kept_median_before": round(float(np.median([a["before_px"] for a in kept])), 2) if kept else None,
                      "kept_median_after": round(float(np.median([a["after_px"] for a in kept])), 2) if kept else None},
        "camera_height_fix_m_by_sequence": {str(k): round(v, 2) for k, v in getattr(run, "seq_height_fix", {}).items()},
        "walls_with_sky_at_top": sum(1 for s in sky if s > 0.3),
        "texture_megapixels": round(texel_px / 1e6, 1),
        "texture_mb_bc1_with_mips": round(texel_px * 0.5 * 4 / 3 / 1e6, 1),
        "roofs": len(getattr(run, "roof_files", {})),
        "roof_source": getattr(getattr(run, "ortho", None), "source", None),
        "texel_m_cap": cfg.texel_m,
        "timing_s": run.timing,
    }


def write(run):
    out = run.out
    (out / "coverage.json").write_text(json.dumps(run.coverage, indent=1))
    with open(out / "skipped.jsonl", "w") as f:
        for s in run.skips:
            f.write(json.dumps(s) + "\n")
    walls = []
    for (bi, wi), r in sorted(run.results.items()):
        walls.append({"bid": run.blds[bi].bid, "wall": wi, **{k: v for k, v in r.items() if k != "file"}})
    (out / "walls.json").write_text(json.dumps(walls, indent=1))
    align = {k: v for k, v in getattr(run, "align_log", {}).items()}
    (out / "alignment.json").write_text(json.dumps(align, indent=1))
    c = run.coverage
    md = [f"# Facade engine run: {c['area']}", "",
          f"- Buildings: {c['buildings']} ({c['buildings_with_imagery']} with a usable street-level view of a wall; "
          f"{c['buildings_mostly_textured']} of those have most of those walls textured, "
          f"{c['buildings_any_textured']} at least one)",
          f"- Walls: {c['walls']} ({c['walls_eligible']} long enough; {c['walls_with_imagery']} with imagery; "
          f"**{c['walls_textured']} textured** = {100 * c['textured_share_of_covered']:.0f} % of the covered ones)",
          f"- Wall area textured: {c['wall_area_m2']['textured']} m2 of {c['wall_area_m2']['with_imagery']} m2 covered "
          f"({c['wall_area_m2']['eligible']} m2 eligible)",
          f"- Fallback reasons: {c['fallback_reasons']}",
          f"- Alignment: {c['alignment']}",
          f"- Camera height fixes by sequence (m, from the walls' ground lines): {c['camera_height_fix_m_by_sequence']}",
          f"- Walls whose top band shows sky (drawn taller than they are): {c['walls_with_sky_at_top']}",
          f"- Textures: {c['texture_megapixels']} Mpx at a {c['texel_m_cap'] * 100:.0f} cm/px cap, about "
          f"{c['texture_mb_bc1_with_mips']} MB as BC1 with mips",
          f"- Roofs: {c['roofs']} cropped from {c['roof_source']}",
          f"- Time (s): {c['timing_s']}", ""]
    (out / "coverage.md").write_text("\n".join(md))
    (run.run_dir / "report.json").write_text(json.dumps({"coverage": c, "skipped": run.skips}, indent=1))
