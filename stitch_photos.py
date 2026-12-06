import sys, json, glob, os
import numpy as np, cv2
from PIL import Image, ImageOps
import pillow_heif
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from mops import harris, anms, descriptors, kabsch

cv2.setNumThreads(1)
np.seterr(divide='ignore', invalid='ignore')
pillow_heif.register_heif_opener()
OUT = 'out'

FOCAL35_DEFAULT = 70.0
BALL_R_MIN, BALL_R_MAX, BALL_MARGIN = 1 / 8, 0.4, 0.2
FIT_SKIP_TOP_DEG, FIT_SKIP_BOTTOM_DEG = 26.0, 55.0
POLE_MASK_TOP, POLE_MASK_BOTTOM = 0.86, 0.70
BALL_CANDIDATES, BALL_SUPPORT_TOL, BALL_MIN_SUPPORT = 15, 0.015, 0.25
MIN_PAIR_INLIERS = 8
VIEW_S, VIEW_FOV, VIEW_STEP = 640, 70.0, 10
PYR_LEVELS = (0, 1)
HARRIS_SIGMA, ANMS_N, ANMS_C = 1.5, 400, 0.9
RATIO, GATE_DEG = 0.8, 12.0
RANSAC_ITERS, RANSAC_DEG, SEED = 3000, 1.0, 0
PANO_W = 3072
SELF_MASK_DEG = 25.0
BA_MAX_RMS = 3.0


def load(path):
    if path.lower().endswith('.dng'):
        import rawpy, exifread
        with open(path, 'rb') as fh:
            f35 = exifread.process_file(fh, details=False).get('EXIF FocalLengthIn35mmFilm')
        with rawpy.imread(path) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), float(str(f35)) if f35 else None
    im = Image.open(path)
    f35 = im.getexif().get_ifd(0x8769).get(41989)
    im = ImageOps.exif_transpose(im).convert('RGB')
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), float(f35) if f35 else None


def refine_circle(G, gx, gy, cx, cy, R):
    pts = []
    for a in np.linspace(0, 2 * np.pi, 720, endpoint=False):
        if abs(np.angle(np.exp(1j * (a + np.pi / 2)))) < np.radians(FIT_SKIP_TOP_DEG):
            continue
        if abs(np.angle(np.exp(1j * (a - np.pi / 2)))) < np.radians(FIT_SKIP_BOTTOM_DEG):
            continue
        rr = np.arange(R * 0.85, R * 1.15)
        xs = np.clip(cx + rr * np.cos(a), 0, G.shape[1] - 1).astype(int)
        ys = np.clip(cy + rr * np.sin(a), 0, G.shape[0] - 1).astype(int)
        m = np.abs(gx[ys, xs] * np.cos(a) + gy[ys, xs] * np.sin(a))
        pts.append((xs[np.argmax(m)], ys[np.argmax(m)]))
    P = np.array(pts, float)
    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(1000):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        A = 2 * np.array([b - a, c - a])
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        c0 = np.linalg.solve(A, [b @ b - a @ a, c @ c - a @ a])
        R0 = np.linalg.norm(a - c0)
        if not 0.8 * R < R0 < 1.2 * R:
            continue
        inl = np.abs(np.linalg.norm(P - c0, axis=1) - R0) < BALL_SUPPORT_TOL * R0
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None:
        return cx, cy, R, 0.0
    Q = P[best]
    sol = np.linalg.lstsq(np.c_[2 * Q, np.ones(len(Q))], (Q ** 2).sum(1), rcond=None)[0]
    c0 = sol[:2]
    R0 = np.sqrt(sol[2] + c0 @ c0)
    return float(c0[0]), float(c0[1]), float(R0), float(best.mean())


def find_ball(im):
    s = 4
    h, w = im.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(im, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA),
                                      cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    rmin, rmax = int(g.shape[1] * BALL_R_MIN), int(g.shape[1] * BALL_R_MAX)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=rmin, param1=60, param2=25, minRadius=rmin, maxRadius=rmax)
    if c is None:
        raise ValueError('no ball found')
    G = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)
    gx, gy = cv2.Sobel(G, cv2.CV_32F, 1, 0), cv2.Sobel(G, cv2.CV_32F, 0, 1)
    best = None
    for x, y, r in c[0][:BALL_CANDIDATES]:
        x, y, r = x * s, y * s, r * s
        if min(x, y, w - x, h - y) < r * (1 + BALL_MARGIN):
            continue
        cx, cy, R, sup = refine_circle(G, gx, gy, x, y, r)
        if sup >= BALL_MIN_SUPPORT and min(cx, cy, w - cx, h - cy) >= R * (1 + BALL_MARGIN):
            best = (cx, cy, R, sup)
            break
    if best is None:
        raise ValueError(f'no circle with clean edges found fully inside the frame (needs {BALL_MARGIN:.0%} of radius clearance from every border)')
    return best[:3]


class Ball:
    def __init__(self, name, im, f35):
        self.name, self.im = name, im
        h, w = im.shape[:2]
        self.f = (f35 or FOCAL35_DEFAULT) / 43.27 * np.hypot(w, h)
        self.pp = np.array([w / 2, h / 2])
        try:
            self.c = find_ball(im)
        except ValueError as e:
            raise SystemExit(f'{name}: {e}')

    def dir2pix(self, d, p=2):
        bx, by, R = self.c
        r = d * np.array([1, -1, -1])
        u = np.array([bx - self.pp[0], by - self.pp[1], self.f])
        u /= np.linalg.norm(u)
        C = u / np.sin(np.arctan(R / self.f))
        ray = np.broadcast_to(u, r.shape).copy()
        for _ in range(6):
            n = r - ray
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            P = C + n
            ray = P / np.linalg.norm(P, axis=-1, keepdims=True)
        ci = -(n * ray).sum(-1)
        mx = self.f * P[..., 0] / P[..., 2] + self.pp[0]
        my = self.f * P[..., 1] / P[..., 2] + self.pp[1]
        w = np.clip((ci - 0.22) / 0.78, 0, 1) ** p
        w[(-n[..., 1] > POLE_MASK_TOP) | (n[..., 1] > POLE_MASK_BOTTOM)] = 0
        return mx.astype(np.float32), my.astype(np.float32), w.astype(np.float32)

    def sample(self, d, p=2):
        mx, my, w = self.dir2pix(d, p)
        return cv2.remap(self.im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), w


def sph(W, H):
    th = (np.arange(W) + .5) / W * 2 * np.pi - np.pi
    ph = np.pi / 2 - (np.arange(H) + .5) / H * np.pi
    th, ph = np.meshgrid(th, ph)
    return np.stack([np.cos(ph) * np.sin(th), np.sin(ph), np.cos(ph) * np.cos(th)], -1)


def Ry(a):
    a = np.radians(a)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


FK = VIEW_S / 2 / np.tan(np.radians(VIEW_FOV / 2))
_yy, _xx = np.mgrid[0:VIEW_S, 0:VIEW_S].astype(np.float64)
RAYS = np.stack([(_xx - VIEW_S / 2) / FK, -(_yy - VIEW_S / 2) / FK, np.ones_like(_xx)], -1)
RAYS /= np.linalg.norm(RAYS, axis=-1, keepdims=True)


def pix2ray(xy, scale):
    x, y = xy[:, 0] * scale, xy[:, 1] * scale
    v = np.stack([(x - VIEW_S / 2) / FK, -(y - VIEW_S / 2) / FK, np.ones_like(x)], 1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def view_features(ball, yaw):
    Rv = Ry(yaw)
    d = RAYS @ Rv.T
    im, w = ball.sample(d, p=1)
    w = w * (np.abs(np.degrees(np.arctan2(d[..., 0], d[..., 2]))) > SELF_MASK_DEG)
    feats = []
    for lvl in PYR_LEVELS:
        f = 2 ** lvl
        s = VIEW_S // f
        g = cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA)
        g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 255
        m = cv2.erode((cv2.resize(w, (s, s)) > 0.05).astype(np.uint8), np.ones((41 // f | 1,) * 2)) > 0
        p, fv = harris(g, m, sigma=HARRIS_SIGMA, edge=20)
        if len(p) == 0:
            continue
        p = anms(p, fv, ANMS_N, ANMS_C)
        xy = p[:, ::-1].astype(np.float64)
        feats.append((lvl, xy, descriptors(g, p), pix2ray(xy, f) @ Rv.T, np.full(len(p), lvl)))
    if not feats:
        return None
    return dict(img=im, w=w,
                xy=np.vstack([x[1] * 2 ** x[0] for x in feats]),
                desc=np.vstack([x[2] for x in feats]),
                ray=np.vstack([x[3] for x in feats]),
                lvl=np.concatenate([x[4] for x in feats]),
                wmean=float(w[VIEW_S // 4:-VIEW_S // 4, VIEW_S // 4:-VIEW_S // 4].mean()))


def gated_match(A, B, Rab, lvl_a, lvl_b):
    va = A['ray'] @ Rab.T
    tree = cKDTree(B['ray'])
    gate = 2 * np.sin(np.radians(GATE_DEG) / 2)
    out = []
    for i, cand in enumerate(tree.query_ball_point(va, gate)):
        cand = sorted(c for c in cand if B['lvl'][c] == A['lvl'][i])
        if len(cand) < 2:
            continue
        d = np.linalg.norm(B['desc'][cand] - A['desc'][i], axis=1)
        o = np.argsort(d, kind='stable')
        if d[o[0]] < RATIO * d[o[1]]:
            out.append((i, cand[o[0]]))
    return out


def ransac_rot(va, vb, R0):
    rng = np.random.default_rng(SEED)
    thr = np.cos(np.radians(RANSAC_DEG))
    best = ((va @ R0.T) * vb).sum(1) > thr
    for _ in range(RANSAC_ITERS):
        i = rng.choice(len(va), 2, replace=False)
        R = kabsch(va[i], vb[i])
        inl = ((va @ R.T) * vb).sum(1) > thr
        if inl.sum() > best.sum():
            best = inl
    R = kabsch(va[best], vb[best]) if best.sum() >= 3 else R0
    for _ in range(3):
        best = ((va @ R.T) * vb).sum(1) > thr
        R = kabsch(va[best], vb[best]) if best.sum() >= 3 else R
    return R, best


def dedupe(va, vb):
    key = np.round(np.c_[va, vb] * 300).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return np.sort(idx)


def pair_correspondences(VF, a, b):
    grid = sorted(VF[a])
    best = None
    for y in range(-180, 180, VIEW_STEP):
        Rab = Ry(y)
        va, vb, src = [], [], []
        for ta in grid:
            tb = int(((ta + y + 180) % 360) - 180)
            A, B = VF[a][ta], VF[b].get(tb)
            if A is None or B is None or A['wmean'] < 0.05 or B['wmean'] < 0.05:
                continue
            for i, j in gated_match(A, B, Rab, None, None):
                va.append(A['ray'][i])
                vb.append(B['ray'][j])
                src.append((ta, tb, i, j))
        if len(va) < 6:
            continue
        va, vb = np.array(va), np.array(vb)
        k = dedupe(va, vb)
        va, vb, src = va[k], vb[k], [src[i] for i in k]
        R, inl = ransac_rot(va, vb, Rab)
        score = int(inl.sum())
        if best is None or score > best['score']:
            best = dict(y=y, R=R, score=score, va=va[inl], vb=vb[inl], n=len(va), src=[s for s, m in zip(src, inl) if m])
    return best


def connected(names, edges):
    seen, todo = {names[0]}, [names[0]]
    while todo:
        a = todo.pop()
        for u, v in edges:
            for x, y in ((u, v), (v, u)):
                if x == a and y not in seen:
                    seen.add(y)
                    todo.append(y)
    return len(seen) == len(names)


def bundle(names, pairs, R_init):
    free = names[1:]
    x0 = np.concatenate([Rotation.from_matrix(R_init[n]).as_rotvec() for n in free])

    def Rs(x):
        R = {names[0]: np.eye(3)}
        for k, n in enumerate(free):
            R[n] = Rotation.from_rotvec(x[3 * k:3 * k + 3]).as_matrix()
        return R

    def res(x):
        R = Rs(x)
        out = []
        for (a, b), p in pairs.items():
            wa = p['va'] @ R[a]
            wb = p['vb'] @ R[b]
            out.append(np.cross(wa, wb).ravel())
        return np.concatenate(out)

    sol = least_squares(res, x0, loss='soft_l1', f_scale=np.sin(np.radians(0.5)), x_scale='jac')
    return Rs(sol.x)


def multiband(imgs, ws, valid, levels=7, pad=256):
    Wt = np.stack(ws)
    S = Wt.sum(0) + 1e-6
    avg = sum(i * w[..., None] for i, w in zip(imgs, ws)) / S[..., None]
    lab = np.argmax(Wt, 0)
    H, W = lab.shape
    ph, pw = (-H) % 2 ** levels, (-(W + 2 * pad)) % 2 ** levels

    def P(x):
        x = np.concatenate([x[:, -pad:], x, x[:, :pad]], 1)
        return cv2.copyMakeBorder(x, 0, ph, 0, pw, cv2.BORDER_REFLECT)

    def gp(x):
        p = [x]
        for _ in range(levels):
            p.append(cv2.pyrDown(p[-1]))
        return p

    def lp(x):
        g = gp(x)
        return [g[i] - cv2.pyrUp(g[i + 1], dstsize=g[i].shape[1::-1]) for i in range(levels)] + [g[levels]]

    acc = None
    for i, im in enumerate(imgs):
        fill = np.where(ws[i][..., None] > 0, im, avg)
        c = [l * m[..., None] for l, m in zip(lp(P(fill)), gp(P((lab == i).astype(np.float32))))]
        acc = c if acc is None else [u + v for u, v in zip(acc, c)]
    r = acc[levels]
    for i in range(levels - 1, -1, -1):
        r = cv2.pyrUp(r, dstsize=acc[i].shape[1::-1]) + acc[i]
    r = r[:H, pad:pad + W]
    r[~valid] = 0
    return np.clip(r, 0, 255).astype(np.uint8), np.clip(avg, 0, 255).astype(np.uint8)


def save_debug(balls, VF, pairs):
    b = balls[0]
    vf = max((v for v in VF[b.name].values() if v is not None), key=lambda v: v['wmean'])
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(vf['img'], cv2.COLOR_BGR2GRAY)).astype(np.float32) / 255
    allp, _ = harris(g, cv2.erode((vf['w'] > 0.05).astype(np.uint8), np.ones((41, 41))) > 0, sigma=HARRIS_SIGMA, edge=20)
    v1, v2 = vf['img'].copy(), vf['img'].copy()
    for y, x in allp:
        cv2.circle(v1, (int(x), int(y)), 2, (0, 0, 255), -1)
    for (x, y), l in zip(vf['xy'], vf['lvl']):
        cv2.circle(v2, (int(x), int(y)), 3 + 3 * int(l), (0, 255, 0) if l == 0 else (255, 128, 0), 2)
    cv2.imwrite(f'{OUT}/B1_harris_vs_anms.jpg', np.hstack([v1, v2]))
    tiles = [cv2.resize(((d.reshape(8, 8) - d.min()) / (np.ptp(d) + 1e-8) * 255).astype(np.uint8), (64, 64),
                        interpolation=cv2.INTER_NEAREST) for d in vf['desc'][:16]]
    cv2.imwrite(f'{OUT}/B2_descriptors.png', np.vstack([np.hstack(tiles[i:i + 8]) for i in (0, 8)]))
    for (a, bn), p in pairs.items():
        if not p['src']:
            continue
        ta, tb = max(set((s[0], s[1]) for s in p['src']), key=lambda t: sum((s[0], s[1]) == t for s in p['src']))
        A, B = VF[a][ta], VF[bn][tb]
        canvas = np.hstack([A['img'], B['img']]).copy()
        for s in p['src']:
            if (s[0], s[1]) != (ta, tb):
                continue
            pa, pb = A['xy'][s[2]], B['xy'][s[3]] + [VIEW_S, 0]
            col = tuple(int(c) for c in np.random.default_rng(s[2]).integers(64, 256, 3))
            cv2.line(canvas, tuple(pa.astype(int)), tuple(pb.astype(int)), col, 1)
            cv2.circle(canvas, tuple(pa.astype(int)), 4, col, 2)
            cv2.circle(canvas, tuple(pb.astype(int)), 4, col, 2)
        cv2.imwrite(f'{OUT}/B3_matches_{a[-3:]}_{bn[-3:]}.jpg', canvas)


def main(paths):
    paths = sorted(paths, key=lambda p: os.path.basename(p).split('.')[0].split('-')[-1])
    balls = [Ball(os.path.basename(p).split('.')[0].split('-')[-1], *load(p)) for p in paths]
    for f in glob.glob(f'{OUT}/*'):
        if os.path.isfile(f):
            os.remove(f)
    names = [b.name for b in balls]
    if len(names) < 2:
        raise SystemExit('need at least 2 photos')
    B = dict(zip(names, balls))
    print('balls', {n: np.round(B[n].c, 1).tolist() for n in names})

    D = sph(2048, 1024)
    for b in balls:
        im, w = b.sample(D, p=1)
        im[w == 0] = 0
        cv2.imwrite(f'{OUT}/ball_{b.name}.jpg', im)

    VF = {b.name: {t: view_features(b, t) for t in range(-180, 180, VIEW_STEP)} for b in balls}

    pairs = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            p = pair_correspondences(VF, names[i], names[j])
            if p is not None and p['score'] >= MIN_PAIR_INLIERS:
                pairs[(names[i], names[j])] = p
            print(names[i], names[j], 'yaw hyp', None if p is None else p['y'],
                  'candidates', None if p is None else p['n'], 'inliers', None if p is None else p['score'])

    R_init = {names[0]: np.eye(3)}
    todo = set(names[1:])
    while todo:
        cand = [(p['score'], a, b) for (a, b), p in pairs.items() if (a in R_init) != (b in R_init)]
        if not cand:
            raise SystemExit(f'no reliable overlap linking {sorted(todo)} to the rest, add a shot between them')
        _, a, b = max(cand)
        if a in R_init:
            R_init[b] = pairs[(a, b)]['R'] @ R_init[a]
            todo.discard(b)
        else:
            R_init[a] = pairs[(a, b)]['R'].T @ R_init[b]
            todo.discard(a)

    while True:
        R = bundle(names, pairs, R_init)
        rms = {k: np.degrees(np.sqrt(np.mean(np.arccos(np.clip(((p['va'] @ R[k[0]]) * (p['vb'] @ R[k[1]])).sum(1), -1, 1)) ** 2)))
               for k, p in pairs.items()}
        worst = max(rms, key=rms.get)
        if rms[worst] <= BA_MAX_RMS:
            break
        if not connected(names, [k for k in pairs if k != worst]):
            raise SystemExit(f'pair {worst} is inconsistent (rms {rms[worst]:.1f} deg) but no other pair links these photos, add a shot between them')
        print('dropping inconsistent pair', worst, 'rms %.1f deg' % rms[worst])
        del pairs[worst]
        R_init = R
    up = np.mean([R[n].T @ np.array([0., 1., 0.]) for n in names], 0)
    up /= np.linalg.norm(up)
    axis = np.cross(up, [0, 1, 0])
    ang = np.arcsin(np.clip(np.linalg.norm(axis), -1, 1))
    Rl = Rotation.from_rotvec(axis / (np.linalg.norm(axis) + 1e-12) * ang).as_matrix()
    R = {n: R[n] @ Rl.T for n in names}
    report = {}
    for (a, b), p in pairs.items():
        e = np.degrees(np.arccos(np.clip(((p['va'] @ R[a]) * (p['vb'] @ R[b])).sum(1), -1, 1)))
        report[f'{a}-{b}'] = dict(inliers=len(e), rms_deg=float(np.sqrt((e ** 2).mean())))
    for n in names:
        y, pch, r = Rotation.from_matrix(R[n]).as_euler('YXZ', degrees=True)
        report[n] = dict(yaw=float(y), pitch=float(pch), roll=float(r))
    print(json.dumps(report, indent=1))
    json.dump(report, open(f'{OUT}/alignment.json', 'w'), indent=1)

    W, H = PANO_W, PANO_W // 2
    Dp = sph(W, H)
    imgs, ws = [], []
    for n in names:
        d = Dp @ R[n].T
        im, w = B[n].sample(d, p=2)
        th = np.arctan2(d[..., 0], d[..., 2])
        w = (w * (1 - 0.97 * np.exp(-(th / np.radians(22)) ** 4))).astype(np.float32)
        imgs.append(im.astype(np.float32))
        ws.append(w)
    k = len(names)
    A, bb = [], []
    for i in range(k):
        for j in range(i + 1, k):
            m = (ws[i] > 0.05) & (ws[j] > 0.05)
            if m.sum() < 1000:
                continue
            s = np.sqrt(m.sum())
            A.append(s * (np.eye(k)[i] - np.eye(k)[j]))
            bb.append(s * (np.log(imgs[j][m] + 1).mean(0) - np.log(imgs[i][m] + 1).mean(0)))
    A.append(10 * np.ones(k))
    bb.append(np.zeros(3))
    g = np.linalg.lstsq(np.array(A), np.array(bb), rcond=None)[0]
    imgs = [im * np.exp(g[i]) for i, im in enumerate(imgs)]
    valid = np.stack(ws).sum(0) > 1e-3
    mb, fe = multiband(imgs, ws, valid)
    cv2.imwrite(f'{OUT}/pano_multiband.jpg', mb)
    cv2.imwrite(f'{OUT}/pano_feather.jpg', fe)
    save_debug(balls, VF, pairs)


IMG_EXT = ('.heic', '.jpg', '.jpeg', '.png', '.dng')


def images_in(folder):
    return sorted(p for p in glob.glob(os.path.join(folder, '*')) if p.lower().endswith(IMG_EXT))


if __name__ == '__main__':
    args = sys.argv[1:] or ['.']
    folders = [a for a in args if os.path.isdir(a)]
    files = [a for a in args if os.path.isfile(a)]
    root = OUT
    jobs = [(os.path.join(root, os.path.basename(os.path.abspath(f))), images_in(f)) for f in folders]
    if files:
        jobs.append((root, files))
    failed = []
    for out, paths in jobs:
        print(f'=== {out}: {len(paths)} photos')
        OUT = out
        os.makedirs(OUT, exist_ok=True)
        try:
            main(paths)
        except SystemExit as e:
            print(f'{out} skipped: {e}')
            failed.append(out)
    if failed:
        sys.exit(f'failed: {failed}')
