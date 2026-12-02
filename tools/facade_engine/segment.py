"""Semantic segmentation: SegFormer-B2 trained on Cityscapes (NVIDIA; ONNX export Xenova/segformer-b2-finetuned-
cityscapes-1024-1024 on Hugging Face, 110 MB, downloaded to <cache>/models/; NVIDIA's SegFormer licence is for
non-commercial use), run with onnxruntime. ROCm / CUDA providers are used when onnxruntime offers them, else the CPU.

Labels (Cityscapes): 0 road, 1 sidewalk, 2 building, 3 wall, 4 fence, 5 pole, 6 traffic light, 7 traffic sign,
8 vegetation, 9 terrain, 10 sky, 11 person, 12 rider, 13 car, 14 truck, 15 bus, 16 train, 17 motorcycle, 18 bicycle.
A facade texel is kept when it is building or wall; everything else in front of a wall (cars, people, trees, poles,
signs, fences) is masked, and sky over a wall's top says the wall is drawn taller than it is.
"""
import logging
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("facade.segment")

REPO = "Xenova/segformer-b2-finetuned-cityscapes-1024-1024"
FILES = ("onnx/model.onnx", "config.json", "preprocessor_config.json")
KEEP = (2, 3)
SKY = 10
GROUND = (0, 1, 9)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PERSP_W = 1024              # perspective / fisheye images are segmented at this width
PANO_W = 2048               # panoramas at this width, the band within PANO_LAT degrees of the horizon only
PANO_LAT = 40.0             # (walls 5-60 m away up to ~15 m tall sit within it)


def model_dir(cache_dir):
    return Path(cache_dir) / "models" / "segformer-b2-cityscapes"


def ensure_model(cache_dir):
    d = model_dir(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        p = d / os.path.basename(f)
        if not p.exists():
            log.info("downloading %s/%s", REPO, f)
            tmp = p.with_suffix(".part")
            urllib.request.urlretrieve(f"https://huggingface.co/{REPO}/resolve/main/{f}", tmp)
            os.replace(tmp, p)
    return d / "model.onnx"


class Segmenter:
    def __init__(self, cache_dir, threads=None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
        so.enable_cpu_mem_arena = False      # (the arena kept each tile's peak: ~2 GB a worker)
        avail = ort.get_available_providers()
        prov = [p for p in ("ROCMExecutionProvider", "MIGraphXExecutionProvider", "CUDAExecutionProvider")
                if p in avail] + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(ensure_model(cache_dir)), so, providers=prov)
        self.provider = self.sess.get_providers()[0]
        self.inp = self.sess.get_inputs()[0].name
        self.cache = Path(cache_dir) / "segment" / "segformer-b2-cityscapes"
        log.info("segmentation on %s", self.provider)

    def _run_one(self, rgb):
        h, w = rgb.shape[:2]
        H, W = max(32, int(round(h / 32)) * 32), max(32, int(round(w / 32)) * 32)
        x = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        logits = self.sess.run(None, {self.inp: np.ascontiguousarray(x)})[0][0]
        lab = logits.argmax(0).astype(np.uint8)
        return cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)

    def _run(self, rgb, tile=(1024, 512), overlap=96):
        """Labels of rgb, in overlapping tiles of at most tile (w, h): SegFormer's attention memory grows with the
        square of the tokens (a 3072 x 1152 strip at once took gigabytes per worker); each tile's middle is kept."""
        h, w = rgb.shape[:2]
        tw, th = tile
        if w <= tw and h <= th:
            return self._run_one(rgb)
        out = np.zeros((h, w), np.uint8)
        xs = list(range(0, max(1, w - tw) + 1, tw - 2 * overlap)) or [0]
        ys = list(range(0, max(1, h - th) + 1, th - 2 * overlap)) or [0]
        if xs[-1] + tw < w:
            xs.append(w - tw)
        if ys[-1] + th < h:
            ys.append(h - th)
        for y in ys:
            for x in xs:
                x1, y1 = min(w, x + tw), min(h, y + th)
                lab = self._run_one(rgb[y:y1, x:x1])
                # (keep the tile's middle: from overlap in, except at the image's own edges)
                kx0 = 0 if x == 0 else overlap
                ky0 = 0 if y == 0 else overlap
                kx1 = (x1 - x) if x1 == w else (x1 - x) - overlap
                ky1 = (y1 - y) if y1 == h else (y1 - y) - overlap
                out[y + ky0:y + ky1, x + kx0:x + kx1] = lab[ky0:ky1, kx0:kx1]
        return out

    def labels(self, image_id, img, pano):
        """(h, w) uint8 labels of img (cached as PNG by image id and size); 255 where not segmented."""
        h, w = img.shape[:2]
        p = self.cache / str(image_id)[-2:] / f"{image_id}_{w}.png"
        if p.exists():
            lab = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if lab is not None and lab.shape == (h, w):
                return lab
        if pano:
            k = PANO_W / w
            small = cv2.resize(img, (PANO_W, int(round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else img
            sh = small.shape[0]
            band = int(sh * PANO_LAT / 180.0)
            r0, r1 = max(0, sh // 2 - band), min(sh, sh // 2 + band)
            # (the seam at +-180 degrees: the band wrapped by a quarter so no object is cut there)
            q = small.shape[1] // 4
            strip = np.concatenate([small[r0:r1, -q:], small[r0:r1], small[r0:r1, :q]], 1)
            lab_s = self._run(strip)[:, q:-q]
            full = np.full((sh, small.shape[1]), 255, np.uint8)
            full[r0:r1] = lab_s
            lab = cv2.resize(full, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            k = PERSP_W / max(w, h)
            small = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img
            lab = cv2.resize(self._run(small), (w, h), interpolation=cv2.INTER_NEAREST)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), lab)
        return lab
