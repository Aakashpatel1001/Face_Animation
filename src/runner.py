import os
import subprocess
import sys

from .config import BASE_DIR
from .utils import find_ffmpeg


def run_export(show, args, audio):
    ff = find_ffmpeg()
    if not ff:
        sys.exit("Video export needs ffmpeg.  Run:  pip install imageio-ffmpeg   (or install ffmpeg)")
    W, H, fps = show.W, show.H, args.fps
    cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-af", "apad", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-t", str(args.duration), "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.export]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(args.duration * fps)
    for f in range(n):
        surf = show.render(f / fps, 1 / fps)
        proc.stdin.write(show.pg.image.tostring(surf, "RGB"))
        if f % 30 == 0:
            print(f"\r  rendering {f * 100 // n:3d}%", end="", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"\r  done -> {args.export}          ")


def run_live(pg, show, args, audio):
    W, H = show.W, show.H
    screen = pg.display.set_mode((W, H), pg.SCALED | pg.RESIZABLE)
    pg.display.set_caption("Face Animation  -  SPACE pause | R restart | F fullscreen | S screenshot | ESC quit")
    try:
        from pygame._sdl2.video import Window
        Window.from_display_module().focus()
    except Exception:
        pass
    print("WINDOW_READY", flush=True)
    clock = pg.time.Clock()
    music = False
    if audio:
        try:
            pg.mixer.init()
            pg.mixer.music.load(audio)
            pg.mixer.music.play(-1)
            music = True
        except Exception as e:
            print(f"[!] could not play audio: {e}")
    t, paused, shot = 0.0, False, 0
    while True:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return
            if e.type == pg.KEYDOWN:
                if e.key == pg.K_SPACE:
                    paused = not paused
                    if music:
                        (pg.mixer.music.pause if paused else pg.mixer.music.unpause)()
                elif e.key == pg.K_r:
                    t = 0.0
                    show.fw.reset()
                    show.trail_d[:] = 0
                    show.trail_f[:] = 0
                    if music:
                        pg.mixer.music.play(-1)
                elif e.key == pg.K_f:
                    pg.display.toggle_fullscreen()
                elif e.key == pg.K_s:
                    name = os.path.join(BASE_DIR, f"screenshot_{shot:02d}.png")
                    pg.image.save(screen, name)
                    shot += 1
                    print("saved", name)
        if not paused:
            t += dt
            if args.loop and t > args.loop_after:
                t = 0.0
                show.fw.reset()
        surf = show.render(t, 0 if paused else dt)
        screen.blit(surf, (0, 0))
        pg.display.flip()
