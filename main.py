import os, sys, argparse, subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))


def step(*args):
    cmd = [sys.executable, *args]
    print('\n>>>', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description='photos/<group>/ -> out -> sharpened -> out_sharpened -> 3d_render')
    ap.add_argument('--groups', nargs='*', help='subset of photos/<group> folders, default all')
    ap.add_argument('--skip-sharpen', action='store_true', help='skip HYPIR sharpening, 3D uses out/ panos')
    ap.add_argument('--skip-3d', action='store_true', help='stop before Pano2Room')
    ap.add_argument('--pano', default='multiband', help="pano fed to Pano2Room: 'feather', anything else multiband")
    ap.add_argument('--ckpt-dir', help='folder with the three Pano2Room checkpoints, if the download fails')
    ap.add_argument('--cache', help='tar file to save and restore the Pano2Room setup (e.g. on Google Drive)')
    a = ap.parse_args()
    photos = os.path.join(ROOT, 'photos')
    groups = sorted(g for g in os.listdir(photos) if os.path.isdir(os.path.join(photos, g)) and (not a.groups or g in a.groups))
    if not groups:
        raise SystemExit(f'no group folders in {photos}')
    sel = ['--groups', *groups]

    step('stitch_photos.py', *[os.path.join('photos', g) for g in groups])
    if not a.skip_sharpen:
        step('sharpen.py', 'out', 'sharpened', *sel)
        step('stitch_sharpened.py', 'sharpened', 'out', 'out_sharpened')
    if not a.skip_3d:
        extra = (['--ckpt-dir', a.ckpt_dir] if a.ckpt_dir else []) + (['--cache', a.cache] if a.cache else [])
        step('pano2room.py', 'out' if a.skip_sharpen else 'out_sharpened', '3d_render', '--fallback', 'out', '--pano', a.pano, *sel, *extra)


if __name__ == '__main__':
    main()
