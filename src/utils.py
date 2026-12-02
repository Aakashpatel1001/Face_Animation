import glob
import os
import shutil
import sys

import numpy as np

from .config import AUDIO_EXT, BASE_DIR, IMG_EXT

_OFFS_CACHE = {}


def sstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (x * 6 - 15) + 10)


def find_photo(explicit=None):
    if explicit:
        if not os.path.isfile(explicit):
            sys.exit(f"Photo not found: {explicit}")
        return explicit
    cands = []
    for f in os.listdir(BASE_DIR):
        p = os.path.join(BASE_DIR, f)
        if os.path.isfile(p) and f.lower().endswith(IMG_EXT) and not f.lower().startswith(("face_animation", "drone_show", "screenshot")):
            cands.append(p)
    if cands:
        return max(cands, key=os.path.getmtime)  # newest photo wins
    demo = sorted(glob.glob(os.path.join(BASE_DIR, "samples", "*")))
    demo = [d for d in demo if d.lower().endswith(IMG_EXT)]
    if demo:
        print("[!] No photo found next to the script - using the demo image. "
              "Put your photo (jpg/png/...) in this folder.")
        return demo[0]
    sys.exit("No photo found. Put a .jpg/.png photo in the project folder")


def find_audio(explicit=None):
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    for f in sorted(os.listdir(BASE_DIR)):
        if f.lower().endswith(AUDIO_EXT):
            return os.path.join(BASE_DIR, f)
    return None


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def offsets(r):
    if r not in _OFFS_CACHE:
        _OFFS_CACHE[r] = [
            (dx, dy)
            for dx in range(-r, r + 1)
            for dy in range(-r, r + 1)
            if 0 < dx * dx + dy * dy <= r * r + 1
        ]
    return _OFFS_CACHE[r]


def stamp(buf, ix, iy, col, r):
    if r > 0:
        dim = (col * 0.5).astype(np.uint8)
        for dx, dy in offsets(r):
            buf[ix + dx, iy + dy] = dim
    buf[ix, iy] = col
