"""Camera models and poses (OpenSfM conventions, as Mapillary's computed_rotation / camera_parameters use them).

OpenSfM (opensfm.org/docs/geometry.html, cam_coord_system.html, read 2026-12-02):
  camera frame: x right, y down, z forward; the pose (R, t) maps world to camera, x_cam = R x_world + t, R from the
  axis-angle vector; the world frame (with GPS) is topocentric: x east, y north, z up.
  normalized image coordinates: origin at the image centre, x right, y down, the larger side has length 1:
    pixel = max(w, h) * n + ((w - 1) / 2, (h - 1) / 2)
  perspective (f, k1, k2):  xn = x/z, yn = y/z, r2 = xn^2 + yn^2, d = 1 + k1 r2 + k2 r2^2, n = f d (xn, yn)
  fisheye (f, k1, k2):       r = |(x, y)|, theta = atan(r / z), d = 1 + k1 theta^2 + k2 theta^4, n = f d theta (x, y) / r
  spherical:                 lon = atan2(x, z), lat = atan(-y / |(x, z)|), n = (lon / 2pi, -lat / 2pi)
Here the world frame is the engine's work frame (a local ENU at the area's centre); a camera's world position comes from
Mapillary's computed_geometry (and a height, see Camera.from_mapillary), its rotation from computed_rotation (relative to
the local ENU at the image, which differs from the work frame's by under 0.01 degrees over a few km).
"""
import math

import numpy as np


def rodrigues(v):
    """Rotation matrix of the axis-angle vector v."""
    v = np.asarray(v, np.float64)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def rot_to_axis_angle(R):
    R = np.asarray(R, np.float64)
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    if th < 1e-12:
        return np.zeros(3)
    if abs(th - math.pi) < 1e-6:            # (180 degrees: the axis from R + I)
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        k = A[i] / k[i]
        return k / np.linalg.norm(k) * th
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return k * th


def look_rotation(forward, up=(0.0, 0.0, 1.0)):
    """World-to-camera R of a camera looking along forward (world), its image up toward up."""
    f = np.asarray(forward, np.float64)
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-9:
        r = np.cross(f, (0.0, 1.0, 0.0))
    r /= np.linalg.norm(r)
    d = np.cross(f, r)          # (camera y: down)
    return np.vstack([r, d, f])


class Camera:
    """A posed camera: kind ('perspective' | 'fisheye' | 'spherical'), image size (w, h), params (f, k1, k2),
    R (world -> camera), C (centre, world)."""

    def __init__(self, kind, w, h, params, R, C, meta=None):
        kind = {"equirectangular": "spherical"}.get(kind, kind)
        if kind not in ("perspective", "fisheye", "spherical"):
            raise ValueError(f"camera type {kind!r}")
        self.kind, self.w, self.h = kind, int(w), int(h)
        p = list(params or [])
        self.f = float(p[0]) if p else 0.85
        self.k1 = float(p[1]) if len(p) > 1 else 0.0
        self.k2 = float(p[2]) if len(p) > 2 else 0.0
        self.R = np.asarray(R, np.float64)
        self.C = np.asarray(C, np.float64)
        self.meta = meta or {}

    def scaled(self, w, h):
        """The same camera for an image of size (w, h) (a thumbnail: normalized coordinates do not change)."""
        c = Camera(self.kind, w, h, (self.f, self.k1, self.k2), self.R, self.C, self.meta)
        return c

    def with_pose(self, R, C):
        return Camera(self.kind, self.w, self.h, (self.f, self.k1, self.k2), R, C, self.meta)

    @property
    def forward(self):
        return self.R[2]                    # (camera z in world)

    def to_cam(self, X):
        return (np.asarray(X, np.float64) - self.C) @ self.R.T

    def project(self, X):
        """World points (..., 3) -> pixels (..., 2) and a validity mask (in front / on the image)."""
        Xc = self.to_cam(X)
        x, y, z = Xc[..., 0], Xc[..., 1], Xc[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.kind == "spherical":
                lon = np.arctan2(x, z)
                lat = np.arctan2(-y, np.hypot(x, z))
                nx, ny = lon / (2 * math.pi), -lat / (2 * math.pi)
                ok = np.isfinite(nx)
            elif self.kind == "perspective":
                xn, yn = x / z, y / z
                r2 = xn * xn + yn * yn
                d = 1 + self.k1 * r2 + self.k2 * r2 * r2
                nx, ny = self.f * d * xn, self.f * d * yn
                ok = (z > 1e-6) & (r2 < 4.0) & (d > 0.2)
            else:
                r = np.hypot(x, y)
                th = np.arctan2(r, z)
                d = 1 + self.k1 * th ** 2 + self.k2 * th ** 4
                s = np.where(r > 1e-12, self.f * d * th / np.where(r > 1e-12, r, 1), self.f / np.where(z > 0, z, 1))
                nx, ny = s * x, s * y
                ok = (th < math.radians(100)) & (d > 0.2)
        m = max(self.w, self.h)
        u = m * nx + (self.w - 1) / 2
        v = m * ny + (self.h - 1) / 2
        ok = ok & (u >= -0.5) & (u <= self.w - 0.5) & (v >= -0.5) & (v <= self.h - 0.5)
        return np.stack([u, v], -1), ok

    def bearing(self, uv):
        """Pixels (..., 2) -> unit rays in the world (perspective: undistorted by fixed-point iteration)."""
        uv = np.asarray(uv, np.float64)
        m = max(self.w, self.h)
        nx = (uv[..., 0] - (self.w - 1) / 2) / m
        ny = (uv[..., 1] - (self.h - 1) / 2) / m
        if self.kind == "spherical":
            lon, lat = nx * 2 * math.pi, -ny * 2 * math.pi
            b = np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
        elif self.kind == "perspective":
            xd, yd = nx / self.f, ny / self.f
            xn, yn = xd.copy(), yd.copy()
            for _ in range(20):
                r2 = xn * xn + yn * yn
                d = 1 + self.k1 * r2 + self.k2 * r2 * r2
                xn, yn = xd / d, yd / d
            b = np.stack([xn, yn, np.ones_like(xn)], -1)
        else:
            rd = np.hypot(nx, ny) / self.f
            th = rd.copy()
            for _ in range(20):
                th = rd / (1 + self.k1 * th ** 2 + self.k2 * th ** 4)
            s = np.where(rd > 1e-12, np.sin(th) / np.where(rd > 1e-12, np.hypot(nx, ny), 1), 0) / 1.0
            b = np.stack([s * nx, s * ny, np.cos(th)], -1)
        b = b / np.linalg.norm(b, axis=-1, keepdims=True)
        return b @ self.R                   # (camera -> world: R^T b)

    def heading_deg(self):
        """The compass heading (degrees from north, clockwise) of the camera's forward axis."""
        f = self.forward
        return math.degrees(math.atan2(f[0], f[1])) % 360

    @classmethod
    def from_mapillary(cls, im, frame_fn, ground_fn, height_m=2.0):
        """im: a Mapillary image dict (mapillary.FIELDS). frame_fn(lat, lon) -> (x, y) in the work frame;
        ground_fn(lat, lon) -> ground z. The camera stands height_m over the ground under it: computed_altitude is
        'from sea level' with no stated datum and drifts metres between reconstructions, so it is not used for z."""
        g = (im.get("computed_geometry") or im.get("geometry"))["coordinates"]
        lon, lat = float(g[0]), float(g[1])
        x, y = frame_fn(lat, lon)
        z = float(ground_fn(lat, lon)) + height_m
        kind = im.get("camera_type") or ("spherical" if im.get("is_pano") else "perspective")
        rv = im.get("computed_rotation")
        if rv is None:              # (no SfM pose: a level camera at the compass angle)
            hd = math.radians(float(im.get("computed_compass_angle") or im.get("compass_angle") or 0.0))
            R = look_rotation((math.sin(hd), math.cos(hd), 0.0))
        else:
            R = rodrigues(rv)
        return cls(kind, im.get("width") or 2048, im.get("height") or 1024, im.get("camera_parameters"), R,
                   (x, y, z), meta={"id": im["id"], "lat": lat, "lon": lon, "sfm": rv is not None})
