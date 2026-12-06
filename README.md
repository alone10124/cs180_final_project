# Christmas Ball to 3D

Put each ball placement's photos in its own folder, `photos/<group>/`, then from this folder:

```bash
pip install numpy scipy opencv-contrib-python scikit-image pillow pillow-heif rawpy exifread tqdm \
            torch diffusers transformers accelerate safetensors huggingface_hub peft
python main.py
```

Outputs:

```
out/<group>/            stitched pano and per-ball maps
sharpened/              sharpened per-ball maps
out_sharpened/<group>/  stitched pano from the sharpened maps
3d_render/<group>/      3DGS.ply, GS_render_video.mp4
```

The repo includes `out/`, `sharpened/` and `out_sharpened/` for the four example groups in `photos/`.

Options: `--groups tiny penthouse`, `--pano feather` (default multiband), `--skip-sharpen`, `--skip-3d`, `--cache /content/drive/MyDrive/p2r_setup.tar`, `--ckpt-dir <folder with the 3 Pano2Room checkpoints>`, `-h` for all.

Sharpening and 3D need an NVIDIA GPU and Linux, e.g. Colab: upload this folder and run `!python main.py`. The first run downloads and builds the models into `models/` (about an hour for Pano2Room). With `--cache` on Drive, later sessions restore it in minutes. Set `HF_TOKEN` if Hugging Face asks for it.

Without a GPU, `python main.py --skip-sharpen --skip-3d` runs only the stitching.

Each step also runs alone:

```bash
python stitch_photos.py photos/<group> ...
python sharpen.py out sharpened
python stitch_sharpened.py sharpened out out_sharpened
python pano2room.py out_sharpened 3d_render
```
