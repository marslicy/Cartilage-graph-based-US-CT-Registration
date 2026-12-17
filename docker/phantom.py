"""Synthetic thoracic phantom (sternum + four pairs of costal cartilages) for the demo.

The authors' CT/US point clouds are not public, so the demo builds a CT-like surface point
cloud of a sternum with the 2nd-5th costal cartilages on both sides, a ground-truth non-rigid
deformation plus a rigid pose change to produce an "ultrasound" copy, and 20 waypoints in the
intercostal spaces (the paper's path-transfer evaluation uses 20 waypoints as well).

Frame of the phantom: x lateral (left/right), y longitudinal (superior +), z anterior, in mm.
Labels: 1 = sternum, 2..5 = 2nd..5th cartilage (same convention as segmentation.classification).
"""

import numpy as np

STERNUM_X = 15.0                 # half width (30 mm wide, the pipeline's template width)
STERNUM_Y = (-50.0, 55.0)        # 105 mm long
CART_Y = (48.0, 18.0, -12.0, -42.0)       # attachment height of the 2nd..5th cartilage
CART_LEN = (35.0, 42.0, 50.0, 58.0)       # lateral length beyond the sternum edge
CART_CURV = (0.0, 0.002, 0.004, 0.006)    # lower cartilages bend upwards (y += c * s^2)
CART_HALF = 5.0                           # half thickness (10 mm)


def surface_z(x, y):
    """Anterior chest curvature."""
    return -0.006 * x ** 2 - 0.001 * y ** 2


def centerline_y(k, s):
    return CART_Y[k] + CART_CURV[k] * s ** 2


def label_xy(x, y):
    """Ground-truth label of planar points (0 = outside the phantom)."""
    labels = np.zeros(len(x), dtype=np.int8)
    ster = (np.abs(x) <= STERNUM_X) & (y >= STERNUM_Y[0]) & (y <= STERNUM_Y[1])
    labels[ster] = 1
    s = np.abs(x) - STERNUM_X
    for k in range(4):
        cart = (~ster) & (s > 0) & (s <= CART_LEN[k]) & (np.abs(y - centerline_y(k, s)) <= CART_HALF)
        labels[cart] = k + 2
    return labels


def sample_surface(rng, density, noise):
    """Uniformly sample the phantom surface with `density` points per mm^2."""
    x_max = STERNUM_X + max(CART_LEN) + 1.0
    y_lo, y_hi = STERNUM_Y[0] - 2.0, STERNUM_Y[1] + 2.0
    n = int(density * (2 * x_max) * (y_hi - y_lo))
    x = rng.uniform(-x_max, x_max, n)
    y = rng.uniform(y_lo, y_hi, n)
    labels = label_xy(x, y)
    keep = labels > 0
    x, y, labels = x[keep], y[keep], labels[keep]
    pts = np.c_[x, y, surface_z(x, y)] + rng.normal(0.0, noise, (len(x), 3))
    return pts, labels


def waypoints():
    """20 waypoints in the intercostal spaces (between consecutive cartilages)."""
    pts = []
    for side in (-1.0, 1.0):
        for k in range(3):
            for s in (10.0, 22.0, 32.0):
                y = 0.5 * (centerline_y(k, s) + centerline_y(k + 1, s))
                pts.append((side * (STERNUM_X + s), y))
        s = 44.0
        y = 0.5 * (centerline_y(2, s) + centerline_y(3, s))
        pts.append((side * (STERNUM_X + s), y))
    pts = np.array(pts)
    return np.c_[pts, surface_z(pts[:, 0], pts[:, 1])]


def rotation(rx, ry, rz):
    rx, ry, rz = np.radians([rx, ry, rz])
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def deform(pts, R, t):
    """Ground-truth CT -> US mapping: smooth non-rigid warp followed by a rigid pose change."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    xw = 1.10 * x
    yw = 0.94 * y + 6.0 * np.sin(x / 30.0)
    zw = z - 0.003 * x ** 2 + 3.0 * np.cos(y / 40.0)
    return (R @ np.c_[xw, yw, zw].T).T + t


def make_case(seed=0):
    """Return a dict with CT/US point clouds, waypoints and ground-truth labels."""
    rng = np.random.default_rng(seed)
    ct_pcd, ct_labels = sample_surface(rng, density=1.2, noise=0.3)
    us_src, us_labels = sample_surface(rng, density=0.8, noise=0.0)
    R = rotation(*rng.uniform(-10.0, 10.0, 2), rng.uniform(-25.0, 25.0))
    t = rng.uniform(-40.0, 40.0, 3)
    us_pcd = deform(us_src, R, t) + rng.normal(0.0, 0.8, us_src.shape)
    ct_pointset = waypoints()
    us_pointset = deform(ct_pointset, R, t)
    return {
        "ct_pcd": ct_pcd,
        "ct_labels": ct_labels,
        "us_pcd": us_pcd,
        "us_labels": us_labels,
        "ct_pointset": ct_pointset,
        "us_pointset": us_pointset,
    }
