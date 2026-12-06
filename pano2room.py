import os, sys, re, json, time, shutil, tarfile, argparse, subprocess, urllib.request, zipfile
from pathlib import Path

P2R_REPO, P2R_COMMIT = 'https://github.com/TrickyGo/Pano2Room.git', 'bbf93ae57086ed700edc6ee445852d4457a9d704'
LUCID_REPO, LUCID_COMMIT = 'https://github.com/luciddreamer-cvlab/LucidDreamer.git', '4ddf48563140c4254c8ce566955d12531b46829c'
CKPT_URL = 'https://www.dropbox.com/scl/fo/348s01x0trt0yxb934cwe/h?rlkey=a96g2incso7g53evzamzo0j0y&dl=1'
CKPT_NAMES = ('big-lama.ckpt', 'omnidata_dpt_depth_v2.ckpt', 'omnidata_dpt_normal_v2.ckpt')
SD2_INPAINT = 'sd2-community/stable-diffusion-2-inpainting'
GPU_CAPS = ('7.5', '8.0', '8.6', '8.9', '9.0')
KEEP = ('3DGS.ply', 'GS_render_video.mp4')


def run(cmd, cwd=None, env=None):
    print('+', ' '.join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), cwd=cwd, env=env, check=True)


class P2R:
    def __init__(self, work):
        self.base = Path(work).resolve()
        self.base.mkdir(parents=True, exist_ok=True)
        self.repo, self.lucid, self.env = self.base / 'Pano2Room', self.base / 'LucidDreamer', self.base / 'env'
        self.py, self.mamba = self.env / 'bin/python', self.base / 'bin/micromamba'
        assert shutil.which('nvidia-smi'), 'an NVIDIA GPU is required'
        self.gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], text=True).strip().splitlines()[0]
        assert self.gpu in GPU_CAPS, f'GPU compute capability {self.gpu} is not supported by this CUDA 11.8 setup'
        e = os.environ.copy()
        e['MAMBA_ROOT_PREFIX'] = str(self.base / 'mamba_root')
        self.mamba_env = dict(e)
        e.update(CUDA_HOME=str(self.env), CONDA_PREFIX=str(self.env), TORCH_CUDA_ARCH_LIST=self.gpu, MAX_JOBS='2',
                 HF_HOME=str(self.base / 'huggingface'), PATH=f"{self.env / 'bin'}:{e['PATH']}",
                 LD_LIBRARY_PATH=f"{self.env / 'lib'}:{e.get('LD_LIBRARY_PATH', '')}")
        self.build_env = e
        self.stamp = self.base / f'setup_done_sm{self.gpu.replace(".", "")}'

    def pip(self, *args):
        run([self.py, '-m', 'pip', 'install', *args], env=self.build_env)

    def build_extension(self, label, target):
        log = self.base / f'{label}_build.log'
        print(f'building {label}, log: {log}', flush=True)
        with log.open('w') as f:
            r = subprocess.run([str(self.py), '-m', 'pip', 'install', '-v', '--no-build-isolation', '--no-cache-dir', str(target)],
                               env=self.build_env, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode:
            print('\n'.join(log.read_text(errors='replace').splitlines()[-70:]))
            raise RuntimeError(f'{label} failed to build, see {log}')

    def setup(self, ckpt_dir=None, cache=None):
        if self.stamp.exists():
            return
        if cache and Path(cache).is_file():
            print('restoring setup from', cache, flush=True)
            with tarfile.open(cache) as t:
                t.extractall(self.base, filter='fully_trusted')
            if self.stamp.exists():
                return
        if not (self.repo / '.git').exists():
            run(['git', 'clone', P2R_REPO, self.repo])
        run(['git', 'checkout', P2R_COMMIT], cwd=self.repo)
        if not (self.lucid / '.git').exists():
            run(['git', 'clone', LUCID_REPO, self.lucid])
        run(['git', 'checkout', LUCID_COMMIT], cwd=self.lucid)
        rast = self.lucid / 'submodules/depth-diff-gaussian-rasterization-min'
        if not (rast / 'third_party/glm').exists():
            run(['git', 'clone', '-q', '--depth', '1', '--branch', '0.9.9.8', 'https://github.com/g-truc/glm.git', rast / 'third_party/glm'])

        if not self.mamba.exists():
            archive = self.base / 'micromamba.tar.bz2'
            urllib.request.urlretrieve('https://micro.mamba.pm/api/micromamba/linux-64/latest', archive)
            with tarfile.open(archive, 'r:bz2') as tf:
                member = next(m for m in tf.getmembers() if m.name == 'bin/micromamba')
                self.mamba.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src, self.mamba.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
            self.mamba.chmod(0o755)
        if not self.py.exists():
            run([self.mamba, 'create', '-y', '-p', self.env, '-c', 'conda-forge', 'python=3.10', 'pip', 'gcc_linux-64=11', 'gxx_linux-64=11'], env=self.mamba_env)
        if not (self.env / 'bin/nvcc').exists():
            run([self.mamba, 'install', '-y', '-p', self.env, '-c', 'nvidia/label/cuda-11.8.0', '-c', 'conda-forge', 'cuda-toolkit=11.8'], env=self.mamba_env)
        self.build_env['CC'] = str(self.env / 'bin/x86_64-conda-linux-gnu-gcc')
        self.build_env['CXX'] = str(self.env / 'bin/x86_64-conda-linux-gnu-g++')

        self.pip('setuptools<70', 'wheel', 'ninja')
        self.pip('torch==2.0.1', 'torchvision==0.15.2', '--index-url', 'https://download.pytorch.org/whl/cu118')
        self.pip('numpy==1.24.4', 'fvcore==0.1.5.post20221221', 'iopath==0.1.10')
        try:
            self.pip('--no-index', '--no-cache-dir', 'pytorch3d', '-f', 'https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu118_pyt201/download.html')
        except subprocess.CalledProcessError:
            self.pip('--no-build-isolation', 'git+https://github.com/facebookresearch/pytorch3d.git@v0.7.4')
        self.build_extension('gaussian_rasterizer', rast)
        self.build_extension('simple_knn', self.lucid / 'submodules/simple-knn')
        self.build_extension('tiny_cuda_nn', 'git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch')
        self.pip('accelerate==0.33.0', 'diffusers==0.30.0', 'huggingface-hub==0.24.6', 'transformers==4.44.2', 'tokenizers==0.19.1',
                 'safetensors==0.4.5', 'albumentations==0.5.2', 'omegaconf==2.3.0', 'hydra-core==1.3.2', 'pytorch-lightning==1.9.0',
                 'torchmetrics==1.2.0', 'timm==0.4.12', 'kornia==0.7.0', 'open3d==0.18.0', 'opencv-python-headless==4.8.1.78',
                 'Pillow==10.2.0', 'scipy==1.10.1', 'scikit-image==0.21.0', 'matplotlib==3.7.3', 'trimesh==3.23.5', 'plyfile==1.0.3',
                 'imageio==2.31.5', 'imageio-ffmpeg==0.4.7', 'einops==0.7.0', 'easydict==1.11', 'loguru==0.7.2', 'lpips==0.1.4',
                 'yacs==0.1.8', 'pandas==2.0.3', 'scikit-learn==1.3.1', 'tensorboard', 'ftfy==6.1.1', 'piq==0.8.0', 'imgaug==0.4.0',
                 'addict==2.4.0', 'h5py', 'icecream', 'webdataset')
        self.pip('--no-deps', 'timm==0.4.12')

        ckpt = self.repo / 'checkpoints'
        for name in CKPT_NAMES:
            if not (ckpt / name).exists() and ckpt_dir and (Path(ckpt_dir) / name).exists():
                shutil.copy2(Path(ckpt_dir) / name, ckpt / name)
        if any(not (ckpt / n).exists() for n in CKPT_NAMES):
            archive = self.base / 'pano2room_checkpoints.zip'
            if not archive.exists():
                urllib.request.urlretrieve(CKPT_URL, archive)
            assert zipfile.is_zipfile(archive), 'checkpoint download was not a zip: pass --ckpt-dir with the three files'
            with zipfile.ZipFile(archive) as z:
                for name in CKPT_NAMES:
                    m = [x for x in z.namelist() if Path(x).name == name]
                    assert m, f'{name} missing from the checkpoint archive'
                    with z.open(m[0]) as src, (ckpt / name).open('wb') as dst:
                        shutil.copyfileobj(src, dst)
        for name in CKPT_NAMES:
            assert (ckpt / name).stat().st_size > 1_000_000, f'{name} is absent or incomplete'

        p = self.repo / 'modules/inpainters/SDFT_inpainter.py'
        p.write_text(p.read_text().replace('stabilityai/stable-diffusion-2-inpainting', SD2_INPAINT))
        self.patch_progress()

        run([self.py, '-c', f"import torch\nfrom diffusers import StableDiffusionInpaintPipeline\nStableDiffusionInpaintPipeline.from_pretrained('{SD2_INPAINT}', torch_dtype=torch.float16)"], env=self.build_env)
        smoke = ('import torch, pytorch3d, tinycudann, open3d, diffusers, kornia, timm\n'
                 'from depth_diff_gaussian_rasterization_min import GaussianRasterizer\n'
                 'from simple_knn._C import distCUDA2\n'
                 'from modules.geo_predictors.PanoFusionDistancePredictor import PanoFusionDistancePredictor\n'
                 'from modules.inpainters import PanoPersFusionInpainter\n'
                 'from modules.geo_predictors import PanoJointPredictor\n'
                 'from gaussian_renderer import render\n'
                 "assert torch.cuda.is_available() and 'vit_base_resnet50_384' in timm.list_models()\n")
        run([self.py, '-c', smoke], cwd=self.repo, env=self.build_env)
        self.stamp.write_text(json.dumps(dict(p2r=P2R_COMMIT, lucid=LUCID_COMMIT, gpu=self.gpu)))
        if cache:
            part = Path(cache).with_suffix('.part')
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            skip = lambda m: None if '/output' in m.name or m.name.endswith('input_panorama.png') or '__pycache__' in m.name else m
            with tarfile.open(part, 'w') as t:
                for item in ('bin', 'env', 'Pano2Room', 'LucidDreamer', 'huggingface', self.stamp.name):
                    t.add(self.base / item, arcname=item, filter=skip)
            part.replace(cache)
            print('setup saved to', cache, flush=True)

    def patch_progress(self):
        p = self.repo / 'pano2room.py'
        src = p.read_text()
        hook = "            self.gaussians.update_learning_rate(iteration)\n"
        mark = "print(f'[gs] {iteration}/{self.opt.iterations}', flush=True)"
        if mark not in src:
            assert src.count(hook) == 1, 'train_GS loop not found, Pano2Room code changed'
            p.write_text(src.replace(hook, hook + "            if iteration % 25 == 0 or iteration == self.opt.iterations:\n                " + mark + "\n"))

    def reconstruct(self, pano, dst):
        self.patch_progress()
        from PIL import Image
        from tqdm.auto import tqdm
        stem = self.base / 'runs' / f"{Path(dst).name}_{time.strftime('%Y%m%d_%H%M%S')}"
        tmp, i = stem, 1
        while tmp.exists():
            tmp, i = Path(f'{stem}_{i}'), i + 1
        tmp.mkdir(parents=True)
        with Image.open(pano) as im:
            w, h = im.size
            assert abs(w / h - 2) < 0.02, f'{pano}: expected a 2:1 equirectangular panorama, got {w}x{h}'
            im.convert('RGB').resize((2048, 1024), Image.Resampling.LANCZOS).save(self.repo / 'input/input_panorama.png')
        link = self.repo / 'output/Pano2Room-results'
        link.parent.mkdir(exist_ok=True)
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            shutil.rmtree(link)
        link.symlink_to(tmp, target_is_directory=True)
        assert not (self.repo / 'output/SDFT_weights').exists(), 'remove output/SDFT_weights to use pretrained inpainting only'

        bar_re, ansi = re.compile(r'(\d+)/(\d+) \['), re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
        overall = tqdm(total=1, desc=Path(dst).name, unit='stage')
        overall.set_postfix_str('load + depth + mesh')
        step = tqdm(total=1, desc='load + depth + mesh', leave=False)
        rounds = None

        def stage_done(label):
            overall.update(1)
            overall.set_postfix_str(label)
            step.reset(total=1)
            step.set_description(label)

        with (tmp / 'run.log').open('w') as log:
            proc = subprocess.Popen([str(self.py), '-u', 'pano2room.py'], cwd=self.repo, env=self.build_env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for raw in proc.stdout:
                log.write(raw)
                if '\x1b[A' in raw:
                    continue
                s = ansi.sub('', raw).strip()
                if not s:
                    continue
                if s.startswith('[gs] '):
                    n, t = map(int, s[5:].split('/'))
                    if step.total != t:
                        step.reset(total=t)
                        step.set_description('3DGS training')
                    step.n = n
                    step.refresh()
                    if n == t:
                        stage_done('render eval views')
                    continue
                m = bar_re.findall(s)
                if m:
                    n, t = map(int, m[-1])
                    if step.total != t:
                        step.reset(total=t)
                    step.n = min(n, t)
                    step.refresh()
                    continue
                if s.startswith('len(pose_dict):'):
                    k = int(s.split(':')[1])
                    if rounds is None:
                        rounds = k
                        overall.reset(total=rounds + 3)
                    overall.update(1)
                    label = f'inpaint round {rounds - k + 1}/{rounds}'
                    overall.set_postfix_str(label)
                    step.set_description(label)
                elif s.startswith('Reading Training Transforms'):
                    stage_done('build scene + 3DGS training')
                elif s.startswith('Result saved at'):
                    overall.update(1)
                    overall.set_postfix_str('done')
            status = proc.wait()
        step.close()
        overall.close()
        if status:
            raise RuntimeError(f'Pano2Room exited with code {status}, see {tmp / "run.log"}')
        os.makedirs(dst, exist_ok=True)
        for name in KEEP:
            assert (tmp / name).exists(), f'{name} was not created, see {tmp / "run.log"}'
            shutil.copy2(tmp / name, Path(dst) / name)
        return tmp


def pano_kind(text):
    if text == 'feather':
        return 'feather'
    if text != 'multiband':
        print(f'--pano {text!r} not recognised, using multiband')
    return 'multiband'


def pick_pano(group, roots, kind='multiband'):
    for r in roots:
        p = Path(r) / group / f'pano_{kind}.jpg'
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pano_root', nargs='?', default='out_sharpened')
    ap.add_argument('dst_root', nargs='?', default='3d_render')
    ap.add_argument('--fallback', default='out')
    ap.add_argument('--pano', default='multiband', help="'feather' uses pano_feather.jpg, anything else pano_multiband.jpg")
    ap.add_argument('--groups', nargs='*')
    ap.add_argument('--work', default='models/pano2room')
    ap.add_argument('--ckpt-dir')
    ap.add_argument('--cache')
    a = ap.parse_args()
    groups = sorted({g for r in (a.pano_root, a.fallback) if os.path.isdir(r) for g in os.listdir(r) if os.path.isdir(os.path.join(r, g))})
    groups = [g for g in groups if not a.groups or g in a.groups]
    if not groups:
        raise SystemExit(f'no <group> folders under {a.pano_root} or {a.fallback}')
    kind = pano_kind(a.pano)
    p2r = P2R(a.work)
    p2r.setup(a.ckpt_dir, a.cache)
    for g in groups:
        pano = pick_pano(g, (a.pano_root, a.fallback), kind)
        if pano is None:
            print(f'{g}: no pano_{kind}.jpg, skipped')
            continue
        print(f'=== {g}: {pano}', flush=True)
        tmp = p2r.reconstruct(pano, Path(a.dst_root) / g)
        print(f'{g}: {", ".join(KEEP)} -> {Path(a.dst_root) / g} (log {tmp / "run.log"})', flush=True)


if __name__ == '__main__':
    main()
