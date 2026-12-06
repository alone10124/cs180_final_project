import sys, os, glob, json
import numpy as np, cv2
from scipy.spatial.transform import Rotation
import stitch_photos as A


def ball_weight(d, p=2):
    n = d + np.array([0., 0., 1.])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ci = n[..., 2]
    w = np.clip((ci - 0.22) / 0.78, 0, 1) ** p
    w[(n[..., 1] > A.POLE_MASK_TOP) | (-n[..., 1] > A.POLE_MASK_BOTTOM)] = 0
    return w.astype(np.float32)


def sample_map(im, d):
    H, W = im.shape[:2]
    th = np.arctan2(d[..., 0], d[..., 2])
    ph = np.arcsin(np.clip(d[..., 1], -1, 1))
    mx = ((th + np.pi) / (2 * np.pi) * W - 0.5).astype(np.float32)
    my = ((np.pi / 2 - ph) / np.pi * H - 0.5).astype(np.float32)
    return cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def find_map(src, name):
    hits = sorted(p for p in glob.glob(os.path.join(src, f'ball_{name}*'))
                  if os.path.splitext(os.path.basename(p))[0] in (f'ball_{name}', f'ball_{name}_sharpened'))
    if not hits:
        raise SystemExit(f'no ball_{name}[_sharpened] image in {src}')
    return hits[0]


def stitch(align_path, src, out):
    rep = json.load(open(align_path))
    names = [k for k, v in rep.items() if 'yaw' in v]
    R = {n: Rotation.from_euler('YXZ', [rep[n]['yaw'], rep[n]['pitch'], rep[n]['roll']], degrees=True).as_matrix() for n in names}
    W, H = A.PANO_W, A.PANO_W // 2
    Dp = A.sph(W, H)
    imgs, ws = [], []
    for n in names:
        path = find_map(src, n)
        im = cv2.imread(path).astype(np.float32)
        d = Dp @ R[n].T
        s = sample_map(im, d)
        w = ball_weight(d) * (sample_map((im.max(-1) > 2).astype(np.float32), d) > 0.99)
        th = np.arctan2(d[..., 0], d[..., 2])
        w = (w * (1 - 0.97 * np.exp(-(th / np.radians(22)) ** 4))).astype(np.float32)
        imgs.append(s)
        ws.append(w)
        print(f'  {n}: {os.path.basename(path)}')
    k = len(names)
    M, b = [], []
    for i in range(k):
        for j in range(i + 1, k):
            m = (ws[i] > 0.05) & (ws[j] > 0.05)
            if m.sum() < 1000:
                continue
            s = np.sqrt(m.sum())
            M.append(s * (np.eye(k)[i] - np.eye(k)[j]))
            b.append(s * (np.log(imgs[j][m] + 1).mean(0) - np.log(imgs[i][m] + 1).mean(0)))
    M.append(10 * np.ones(k))
    b.append(np.zeros(3))
    g = np.linalg.lstsq(np.array(M), np.array(b), rcond=None)[0]
    imgs = [im * np.exp(g[i]) for i, im in enumerate(imgs)]
    valid = np.stack(ws).sum(0) > 1e-3
    mb, fe = A.multiband(imgs, ws, valid)
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, 'pano_multiband.jpg'), mb)
    cv2.imwrite(os.path.join(out, 'pano_feather.jpg'), fe)


if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else 'sharpened'
    align_root = sys.argv[2] if len(sys.argv) > 2 else 'out'
    out_root = sys.argv[3] if len(sys.argv) > 3 else 'out_sharpened'
    for ap in sorted(glob.glob(os.path.join(align_root, '*', 'alignment.json'))):
        folder = os.path.basename(os.path.dirname(ap))
        print(f'=== {folder}')
        try:
            stitch(ap, src, os.path.join(out_root, folder))
        except SystemExit as e:
            print(f'  skipped: {e}')
