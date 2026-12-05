import numpy as np, cv2
from skimage.feature import corner_harris, peak_local_max
from scipy.spatial import cKDTree


def harris(gray, mask, sigma=1.5, min_dist=3, edge=24):
    h = corner_harris(gray, method='eps', sigma=sigma)
    pts = peak_local_max(h, min_distance=min_dist, threshold_rel=0.01, exclude_border=edge)
    pts = pts[mask[pts[:, 0], pts[:, 1]]]
    return pts, h[pts[:, 0], pts[:, 1]]


def anms(pts, f, n=600, c=0.9):
    o = np.argsort(-f, kind='stable')
    pts, f = pts[o], f[o]
    r = np.full(len(pts), np.inf)
    for i in range(1, len(pts)):
        strong = f[:i] * c > f[i]
        if strong.any():
            r[i] = np.min(((pts[:i][strong] - pts[i]) ** 2).sum(1))
    keep = np.argsort(-r, kind='stable')[:n]
    return pts[keep]


def descriptors(gray, pts, win=40, s=8):
    blur = cv2.GaussianBlur(gray, (0, 0), win / s / 2)
    off = (np.arange(s) - (s - 1) / 2) * (win / s)
    gy, gx = np.meshgrid(off, off, indexing='ij')
    out = []
    for y, x in pts:
        p = cv2.remap(blur, (x + gx).astype(np.float32), (y + gy).astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT).ravel()
        out.append((p - p.mean()) / (p.std() + 1e-8))
    return np.array(out, np.float32)


def match(d1, d2, ratio=0.6):
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), int)
    dist, idx = cKDTree(d2).query(d1, k=2)
    ok = dist[:, 0] < ratio * dist[:, 1]
    back = cKDTree(d1).query(d2, k=1)[1]
    ok &= back[idx[:, 0]] == np.arange(len(d1))
    return np.c_[np.nonzero(ok)[0], idx[ok, 0]]


def kabsch(a, b):
    U, _, Vt = np.linalg.svd(b.T @ a)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def ransac_rotation(va, vb, iters=5000, thr_deg=1.5, seed=0):
    rng = np.random.default_rng(seed)
    thr = np.cos(np.radians(thr_deg))
    best = np.zeros(len(va), bool)
    if len(va) < 4:
        return np.eye(3), best
    for _ in range(iters):
        i = rng.choice(len(va), 4, replace=False)
        R = kabsch(va[i], vb[i])
        inl = ((va @ R.T) * vb).sum(1) > thr
        if inl.sum() > best.sum():
            best = inl
    R = kabsch(va[best], vb[best]) if best.sum() >= 3 else np.eye(3)
    return R, best
