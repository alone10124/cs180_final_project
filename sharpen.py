import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys, gc, glob, json, hashlib, argparse, subprocess
from pathlib import Path
import numpy as np, cv2

CAST_BY_GROUP = {'penthouse': None}  # group folder -> cast, others use COLOR_CAST (penthouse ball is silver)
COLOR_CAST = 'grayworld'             # None | 'reflector' | 'grayworld'
REFLECTOR_F0 = (1.0, 0.766, 0.336)
CLIP_PROTECT = (0.85, 0.98)
HAZE = 0.8
PROC_SCALE = 'auto'
GAMMA, STRETCH_PCT = 0.65, 99.5
POLE_EXCLUDE = 0.15

LUM_REF = 50
NODATA_DARK = 15
NODATA_MIN_FRAC = 0.01
IMPULSE_K = 3.0
ART_LO, ART_HI, ART_BLUR = 0.6, 1.2, 3

STRUCT_K, COH_POW = 2.0, 2.0
EVID_DILATE = 6
EVID_FULL = 0.25

HYPIR_PROMPT = ''
HYPIR_UPSCALE = 2
HYPIR_LORA_RANK = 256
TANGENT_FOV = 100
LF_SIGMA = 0.0
GATE = True
RES_MAX = 0.5
SEED = 0

HYPIR_REPO, HYPIR_COMMIT = 'https://github.com/XPixelGroup/HYPIR.git', 'b61d107c6cef38f01a93c7833558869731cfa8c1'
SD21_REPOS = ['stabilityai/stable-diffusion-2-1-base', 'Manojb/stable-diffusion-2-1-base', 'RedbeardNZ/stable-diffusion-2-1-base']
HYPIR_W_REPOS = ['lxq007/HYPIR', 'jkwang28/HYPIR']
LORA_MODULES = ['to_k', 'to_q', 'to_v', 'to_out.0', 'conv', 'conv1', 'conv2', 'conv_shortcut', 'conv_out', 'proj_in', 'proj_out', 'ff.net.2', 'ff.net.0.proj']
SETTINGS = {k: v for k, v in dict(globals()).items() if k.isupper() and not k.startswith(('HYPIR_REPO', 'SD21_REPOS', 'HYPIR_W_REPOS', 'LORA'))}


def blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def rgb2lab(x):
    return cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2Lab)


def srgb2lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin2srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def cast_for(group):
    return CAST_BY_GROUP.get(group, COLOR_CAST)


def color_correct(img, cast):
    lin = srgb2lin(img)
    if cast:
        if cast == 'reflector':
            gain = 1 / np.asarray(REFLECTOR_F0, np.float32)
        else:
            L = lin.mean(-1)
            m = (L > np.percentile(L, 5)) & (L < np.percentile(L, 99.5))
            gain = lin[m].mean() / lin[m].mean(0)
        gain = gain / gain.min()
        t = np.clip((img.min(-1, keepdims=True) - CLIP_PROTECT[0]) / (CLIP_PROTECT[1] - CLIP_PROTECT[0]), 0, 1)
        lin = lin * (gain * (1 - t) + t)
        lin = lin / max(np.percentile(lin.max(-1), 99.5), 1e-3)
    if HAZE > 0:
        floor = np.percentile(lin.reshape(-1, 3), 1, axis=0)
        lin = (lin - HAZE * floor) / (1 - HAZE * floor)
    return lin2srgb(lin).astype(np.float32)


def upsample_period(raw, lo=2, hi=32):
    g = raw.mean(-1)
    ps = np.arange(lo, hi, 0.25)
    score = np.zeros_like(ps)
    for ax in (0, 1):
        d = np.abs(np.diff(g, axis=ax)).mean(axis=1 - ax)
        d = d - d.mean()
        ac = np.correlate(d, d, 'full')[len(d) - 1:]
        ac = ac / ac[0]
        lags = np.arange(len(ac))
        score += [np.mean([np.interp(k * p, lags, ac) for k in range(1, 5)]) for p in ps]
    score /= 2
    return (1.0 if score.max() < 0.3 else float(ps[np.argmax(score >= 0.8 * score.max())]))


def tone(x, r):
    return (np.clip(x / r['scale'], 0, 1) ** GAMMA).astype(np.float32)


def inv_tone(x, r):
    return np.clip(x, 0, 1) ** (1 / GAMMA) * r['scale']


def tangent_views(fov):
    rows = ((0, 6), (55, 4), (-55, 4), (90, 1), (-90, 1))
    return [(fov, 360 * k / n + (180 / n if p else 0), p) for p, n in rows for k in range(n)]


def _rot(yaw, pitch):
    y, p = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Ry @ Rx


def e2p(erp, fov, yaw, pitch, size):
    H, W = erp.shape[:2]
    f = 0.5 * size / np.tan(np.radians(fov) / 2)
    u, v = np.meshgrid(np.arange(size) - (size - 1) / 2, np.arange(size) - (size - 1) / 2)
    d = np.stack([u, -v, np.full_like(u, f)], -1) @ _rot(yaw, pitch).T
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(d[..., 1] / np.linalg.norm(d, axis=-1))
    mx = ((lon / (2 * np.pi) + 0.5) * W - 0.5).astype(np.float32)
    my = ((0.5 - lat / np.pi) * H - 0.5).astype(np.float32)
    ep = cv2.copyMakeBorder(erp, 0, 0, 8, 8, cv2.BORDER_WRAP)
    return cv2.remap(ep, mx + 8, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def p2e(faces, views, H, W):
    lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi
    lon, lat = np.meshgrid(lon, lat)
    d = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    for face, (fov, yaw, pitch) in zip(faces, views):
        size = face.shape[0]
        f = 0.5 * size / np.tan(np.radians(fov) / 2)
        c = d @ _rot(yaw, pitch)
        z = c[..., 2]
        ok = z > 1e-3
        u = np.where(ok, f * c[..., 0] / np.maximum(z, 1e-3), -1e6)
        v = np.where(ok, -f * c[..., 1] / np.maximum(z, 1e-3), -1e6)
        w = np.clip(1 - np.maximum(np.abs(u), np.abs(v)) / ((size - 1) / 2), 0, 1) ** 2 * ok
        s = cv2.remap(face, (u + (size - 1) / 2).astype(np.float32), (v + (size - 1) / 2).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        acc += s * w[..., None]
        wsum += w[..., None]
    return np.clip(acc / np.maximum(wsum, 1e-6), 0, 1)


def write(path, x):
    cv2.imwrite(str(path), (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1])


def prep(p, cast):
    orig = cv2.imread(p, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
    full = color_correct(orig, cast)
    f = upsample_period(full) if PROC_SCALE == 'auto' else float(PROC_SCALE)
    raw = cv2.resize(full, (round(full.shape[1] / f), round(full.shape[0] / f)), interpolation=cv2.INTER_AREA) if f > 1 else full
    r = dict(name=Path(p).stem, cast=cast, orig=orig, full=full, factor=f, scale=float(np.percentile(raw, STRETCH_PCT)))
    x0 = tone(raw, r)
    H, W = x0.shape[:2]

    lab = rgb2lab(x0)
    hp = lab[..., 1:] - np.stack([cv2.medianBlur(lab[..., c].copy(), 5) for c in (1, 2)], -1)
    nmap = blur(np.abs(hp).mean(-1), 6)
    nmap = np.clip(nmap / np.median(nmap), 0.5, 4.0)
    lmed = blur(cv2.medianBlur(np.clip(lab[..., 0] * 2.55, 0, 255).astype(np.uint8), 9).astype(np.float32) / 2.55, 6)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, min(H, W) // 25) | 1,) * 2)
    cand = cv2.morphologyEx(cv2.morphologyEx((lmed < NODATA_DARK).astype(np.uint8), cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(cand)
    nodata = np.isin(lbl, [j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] >= NODATA_MIN_FRAC * H * W]).astype(np.float32)
    nodata_soft = blur(nodata, 4)
    conf = np.clip(1 / np.maximum(nmap, nodata_soft * 4), 0, 1) * np.clip(blur(lab[..., 0], 4) / LUM_REF, 0, 1) * (1 - nodata_soft)

    L0 = lab[..., 0]
    Lm = cv2.medianBlur(L0, 3)
    dev = np.abs(L0 - Lm)
    lab[..., 0] = np.where(dev > IMPULSE_K * (cv2.blur(dev, (7, 7)) + 1e-3), Lm, L0)
    x = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)
    fill = blur(cv2.medianBlur((x0 * 255 + 0.5).astype(np.uint8), 9).astype(np.float32) / 255, 25)
    x = (1 - nodata_soft[..., None]) * x + nodata_soft[..., None] * fill

    Ln = lab[..., 0] / 100
    fine, coarse = blur(Ln, 0.8) - blur(Ln, 1.6), blur(Ln, 2.5) - blur(Ln, 5.0)
    ratio = blur(fine * fine, 6) / (blur(coarse * coarse, 6) + 1e-6)
    artifact = blur(np.clip((ratio - ART_LO) / (ART_HI - ART_LO), 0, 1), 3).astype(np.float32)
    base = ((1 - artifact[..., None]) * x + artifact[..., None] * blur(x, ART_BLUR)).astype(np.float32)

    pole = np.zeros((H, W), np.float32)
    if POLE_EXCLUDE > 0:
        m = int(POLE_EXCLUDE * H)
        pole[:m], pole[-m:] = 1, 1
        pole = blur(pole, max(2, m / 4))
    r.update(x0=x0, base=base, H=H, W=W, conf=conf.astype(np.float32), nodata=nodata, nodata_soft=nodata_soft, artifact=artifact, pole=pole)
    return r


def evidence_map(r):
    Lb = blur(rgb2lab(r['base'])[..., 0] / 100, 1.0)
    gx, gy = cv2.Sobel(Lb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lb, cv2.CV_32F, 0, 1, ksize=3)
    Jxx, Jyy, Jxy = blur(gx * gx, 3), blur(gy * gy, 3), blur(gx * gy, 3)
    energy = np.sqrt(Jxx + Jyy)
    coherence = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-8)
    floor = float(np.median(energy[r['nodata'] == 0]))
    structure = np.clip((energy - floor) / (STRUCT_K * floor), 0, 1) * coherence ** COH_POW
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EVID_DILATE + 1,) * 2)
    structure = blur(cv2.dilate(structure, k), EVID_DILATE / 2)
    r['evidence'] = (np.sqrt(r['conf']) * structure * (1 - r['nodata_soft']) * (1 - r['pole']) * (1 - r['artifact'])).astype(np.float32)


def sharpen(r, hypir):
    k = HYPIR_UPSCALE
    H, W = r['H'] * k, r['W'] * k
    up = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)
    views = tangent_views(TANGENT_FOV)
    sz = int(round(r['W'] * TANGENT_FOV / 360 / 8)) * 8
    raw = p2e([hypir(e2p(r['base'], *v, sz)) for v in views], views, H, W)
    base_hi = up(r['base'])
    locked = blur(base_hi, LF_SIGMA * k) + raw - blur(raw, LF_SIGMA * k) if LF_SIGMA > 0 else raw
    w = (1 - np.clip(up(r['nodata_soft']), 0, 1)) * (1 - np.clip(up(r['pole']), 0, 1)) * (1 - np.clip(up(r['artifact']), 0, 1))
    if GATE:
        w = w * np.clip(up(r['evidence']) / EVID_FULL, 0, 1)
    r.update(raw=raw, base_hi=base_hi, weight=w, sharp=np.clip(base_hi + w[..., None] * np.clip(locked - base_hi, -RES_MAX, RES_MAX), 0, 1))


def sharpen_file(p, cast, hypir):
    r = prep(p, cast)
    evidence_map(r)
    sharpen(r, hypir)
    Hf, Wf = r['full'].shape[:2]
    return r, np.clip(cv2.resize(inv_tone(r['sharp'], r), (Wf, Hf), interpolation=cv2.INTER_CUBIC), 0, 1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def setup(models):
    hypir_dir, sd21, wpath = models / 'HYPIR', models / 'sd21base', models / 'HYPIR_sd2.pth'
    models.mkdir(parents=True, exist_ok=True)
    if not hypir_dir.exists():
        subprocess.run(['git', 'clone', '-q', HYPIR_REPO, str(hypir_dir)], check=True)
    subprocess.run(['git', '-C', str(hypir_dir), 'checkout', '-q', HYPIR_COMMIT], check=True)
    from huggingface_hub import hf_hub_download, snapshot_download
    if not (sd21 / 'unet').exists():
        for repo in SD21_REPOS:
            try:
                snapshot_download(repo, local_dir=str(sd21), allow_patterns=['model_index.json', 'scheduler/*', 'tokenizer/*', 'text_encoder/*', 'vae/*', 'unet/*'],
                                  ignore_patterns=['*.bin', '*fp16*', '*.ckpt'])
                (sd21 / 'SOURCE.txt').write_text(repo)
                break
            except Exception as e:
                print(f'{repo}: {type(e).__name__}')
    if not wpath.exists():
        for repo in HYPIR_W_REPOS:
            try:
                wpath.write_bytes(Path(hf_hub_download(repo, 'HYPIR_sd2.pth', token=os.environ.get('HF_TOKEN') or None)).read_bytes())
                break
            except Exception as e:
                print(f'{repo}: {type(e).__name__}: {str(e)[:120]}')
    if not (sd21 / 'unet').exists() or not wpath.exists():
        raise SystemExit('model download failed: see https://huggingface.co/lxq007/HYPIR, set HF_TOKEN if needed')
    return hypir_dir, sd21, wpath


def load_hypir(hypir_dir, sd21, wpath, dev):
    import torch
    torch.set_grad_enabled(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    import peft.import_utils, peft.tuners.lora.torchao, peft.utils.quantization_utils
    for m in (peft.import_utils, peft.tuners.lora.torchao, peft.utils.quantization_utils):
        if hasattr(m, 'is_torchao_available'):
            m.is_torchao_available = lambda: False
    sys.path.insert(0, str(hypir_dir))
    from HYPIR.enhancer.sd2 import SD2Enhancer
    hyp = SD2Enhancer(base_model_path=str(sd21), weight_path=str(wpath), lora_modules=LORA_MODULES,
                      lora_rank=HYPIR_LORA_RANK, model_t=200, coeff_t=200, device=dev)
    if dev != 'cuda':
        hyp.weight_dtype = torch.float32
    hyp.init_models()

    def hypir(im):
        torch.manual_seed(SEED)
        x = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))[None].clamp(0, 1)
        return hyp.enhance(lq=x, prompt=HYPIR_PROMPT, scale_by='factor', upscale=HYPIR_UPSCALE, patch_size=512, stride=256,
                           return_type='pt')[0].permute(1, 2, 0).numpy()
    return hypir


def inputs(out_root, groups):
    found = []
    for g in sorted(os.listdir(out_root)):
        if groups and g not in groups:
            continue
        for p in sorted(glob.glob(os.path.join(out_root, g, 'ball_*.jpg'))):
            found.append((g, p))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_root', nargs='?', default='out')
    ap.add_argument('sharp_root', nargs='?', default='sharpened')
    ap.add_argument('--groups', nargs='*')
    ap.add_argument('--models', default='models')
    ap.add_argument('--device', default=None)
    a = ap.parse_args()
    import torch
    dev = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    todo = inputs(a.out_root, a.groups)
    if not todo:
        raise SystemExit(f'no ball_*.jpg under {a.out_root}/<group>/')
    hypir_dir, sd21, wpath = setup(Path(a.models))
    hypir = load_hypir(hypir_dir, sd21, wpath, dev)
    os.makedirs(a.sharp_root, exist_ok=True)
    import diffusers, transformers
    manifest = dict(settings=SETTINGS, device=dev, torch=torch.__version__, diffusers=diffusers.__version__, transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else None, hypir_commit=HYPIR_COMMIT,
                    hypir_weights_sha256=sha256(wpath), sd21_source=(sd21 / 'SOURCE.txt').read_text() if (sd21 / 'SOURCE.txt').exists() else None,
                    images=[])
    for i, (g, p) in enumerate(todo, 1):
        cast = cast_for(g)
        r, out = sharpen_file(p, cast, hypir)
        dst = os.path.join(a.sharp_root, f"{r['name']}_sharpened.png")
        write(dst, out)
        manifest['images'].append(dict(group=g, input=p, input_sha256=sha256(p), output=dst, output_sha256=sha256(dst), cast=cast,
                                       work_size=[r['W'], r['H']], factor=r['factor']))
        print(f"[{i}/{len(todo)}] {g}/{r['name']}: cast {cast}, worked at {r['W']}x{r['H']}, evidence > {EVID_FULL}: {(r['evidence'] > EVID_FULL).mean():.1%}", flush=True)
        del r, out
        gc.collect()
    with open(os.path.join(a.sharp_root, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)


if __name__ == '__main__':
    main()
