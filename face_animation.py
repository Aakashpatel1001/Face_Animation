#!/usr/bin/env python3
"""
FACE ANIMATION  -  turn your photo into a night-sky light show.

    swarm launches  ->  vortex  ->  glowing sphere  ->  morphs into YOUR PORTRAIT
    (with fireworks, twinkling stars, a city skyline and a camera sway)

Usage
-----
    python face_animation.py                    # plays live; uses the photo in this folder
    python face_animation.py --photo me.jpg     # pick a specific photo
    python face_animation.py --export show.mp4  # render a video file (1080x1920) instead
    python face_animation.py --help             # all options

Controls (live window):  SPACE pause | R restart | F fullscreen | S screenshot | ESC quit
"""
import argparse
import os
import sys

from src.config import WINDOW_ASPECT
from src.runner import run_export, run_live
from src.show import Show
from src.utils import find_audio, find_photo


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Photo -> night-sky face light animation")
    ap.add_argument("--photo", help="path to your photo (default: newest image in this folder)")
    ap.add_argument("--drones", type=int, default=7000, help="number of light points (default 7000)")
    ap.add_argument("--export", metavar="OUT.mp4", help="render to a video file instead of a live window")
    ap.add_argument("--duration", type=float, default=28.0, help="seconds to render when exporting")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default=None, help="WxH, e.g. 1280x720 (wide) or 720x1280 (tall)")
    ap.add_argument("--text", help='optional caption made of lights under the portrait, e.g. --text "AARZOO"')
    ap.add_argument("--color", choices=["warm", "photo", "white", "cyber", "ice", "sunset", "emerald", "rainbow", "custom"],
                    default="warm", help="light colours on the portrait")
    ap.add_argument("--custom-color", default="#ffb88c", help="hex color when --color custom is used")
    ap.add_argument("--bg", choices=["auto", "strong", "center", "circle", "ai", "keep"], default="auto",
                    help="background removal mode")
    ap.add_argument("--dark-cut", type=float, default=16, help="%% of darkest pixels left empty (0-60). Higher = more contrast")
    ap.add_argument("--invert", action="store_true", help="use if your photo has a bright background / dark subject looks wrong")
    ap.add_argument("--music", help="audio file to play (default: any mp3/wav in this folder)")
    ap.add_argument("--no-music", action="store_true")
    ap.add_argument("--loop", action="store_true", help="restart automatically (live mode)")
    ap.add_argument("--loop-after", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=7)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.export:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    try:
        import pygame as pg
    except ImportError:
        sys.exit("pygame is missing.  Run:  pip install -r requirements-desktop.txt")
    pg.init()

    if args.size:
        W, H = (int(v) for v in args.size.lower().split("x"))
    elif args.export:
        W, H = 1080, 1920
    else:
        try:
            dh = pg.display.get_desktop_sizes()[0][1]
        except Exception:
            dh = 1000
        H = min(1280, int(dh * 0.88))
        if WINDOW_ASPECT > 1:
            H = min(H, 720)
        W = int(H * WINDOW_ASPECT)
    W, H = W // 2 * 2, H // 2 * 2
    if args.export:
        pg.display.set_mode((1, 1))

    photo = find_photo(args.photo)
    print("Photo:", os.path.basename(photo), flush=True)
    show = Show(pg, W, H, photo, args)
    audio = None if args.no_music else find_audio(args.music)
    if audio:
        print("Music:", os.path.basename(audio), flush=True)

    if args.export:
        run_export(show, args, audio)
    else:
        run_live(pg, show, args, audio)
    pg.quit()


if __name__ == "__main__":
    main()
