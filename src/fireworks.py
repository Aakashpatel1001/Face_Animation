import math
import numpy as np

from .config import FIREWORK_START, T_FACE_FORMED
from .utils import stamp

PALETTE = np.array(
    [
        [255, 90, 160],
        [255, 210, 80],
        [90, 255, 160],
        [80, 200, 255],
        [190, 110, 255],
        [255, 140, 60],
        [255, 255, 255],
    ],
    np.float32,
) / 255


class Fireworks:
    def __init__(self, W, H, rng, U=None):
        self.W, self.H, self.rng = W, H, rng
        self.U = U or W
        self.reset()

    def reset(self):
        self.p = np.zeros((0, 2), np.float32)
        self.v = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)
        self.maxlife = np.zeros(0, np.float32)
        self.g = np.zeros(0, np.float32)
        self.col = np.zeros((0, 3), np.float32)
        self.next_t = FIREWORK_START

    def burst(self, cx, cy):
        r, W = self.rng, self.U
        kind = r.choice(["peony", "ring", "willow", "peony"])
        col = PALETTE[r.integers(0, len(PALETTE) - 1)]
        s0 = W * r.uniform(0.17, 0.26)
        if kind == "ring":
            n = 110
            a = np.linspace(0, 2 * np.pi, n, endpoint=False)
            tilt = r.uniform(0.35, 1.0)
            v = np.stack([np.cos(a) * s0, np.sin(a) * s0 * tilt], 1)
            life, g, c = np.full(n, 1.5), np.full(n, W * 0.05), np.tile(col, (n, 1))
        elif kind == "willow":
            n = 170
            a = r.uniform(0, 2 * np.pi, n)
            sp = s0 * r.uniform(0.3, 1.0, n)
            v = np.stack([np.cos(a) * sp, np.sin(a) * sp], 1)
            life, g = r.uniform(2.2, 3.4, n), np.full(n, W * 0.16)
            c = np.tile(np.array([1.0, 0.78, 0.35], np.float32), (n, 1))
        else:
            n = 230
            a = r.uniform(0, 2 * np.pi, n)
            sp = s0 * r.uniform(0.82, 1.0, n)
            v = np.stack([np.cos(a) * sp, np.sin(a) * sp], 1)
            life, g = r.uniform(1.4, 2.1, n), np.full(n, W * 0.07)
            c = np.tile(col, (n, 1))
            c = np.where((r.random(n) < 0.25)[:, None], np.array([1, 1, 1.0]), c)
        self.p = np.concatenate([self.p, np.tile([cx, cy], (n, 1)).astype(np.float32)])
        self.v = np.concatenate([self.v, v.astype(np.float32)])
        self.life = np.concatenate([self.life, life.astype(np.float32)])
        self.maxlife = np.concatenate([self.maxlife, life.astype(np.float32)])
        self.g = np.concatenate([self.g, g.astype(np.float32)])
        self.col = np.concatenate([self.col, c.astype(np.float32)])

    def update(self, t, dt):
        W, H, r = self.W, self.H, self.rng
        while t >= self.next_t:
            zone = r.random()
            if zone < 0.38:
                fx = r.uniform(0.08, 0.30)
            elif zone < 0.76:
                fx = r.uniform(0.70, 0.92)
            else:
                fx = r.uniform(0.30, 0.70)
            fy = r.uniform(0.07, 0.20) if 0.30 < fx < 0.70 else r.uniform(0.08, 0.42)
            self.burst(fx * W, fy * H)
            self.next_t += r.uniform(0.7, 1.7) if t < T_FACE_FORMED else r.uniform(0.9, 1.9)
        if len(self.life):
            self.v *= math.exp(-1.7 * dt)
            self.v[:, 1] += self.g * dt
            self.p += self.v * dt
            self.life -= dt
            alive = self.life > 0
            if not alive.all():
                for k in ("p", "v", "life", "maxlife", "g", "col"):
                    setattr(self, k, getattr(self, k)[alive])

    def draw(self, buf, rad):
        if not len(self.life):
            return
        f = np.clip(self.life / self.maxlife, 0, 1) ** 0.6
        f *= 0.75 + 0.25 * self.rng.random(len(f))  # sparkle
        col = np.clip(self.col * f[:, None] * 255, 0, 255).astype(np.uint8)
        ix, iy = self.p[:, 0].astype(int), self.p[:, 1].astype(int)
        W, H = buf.shape[:2]
        ok = (ix > 1) & (ix < W - 2) & (iy > 1) & (iy < H - 2)
        ix, iy, col = ix[ok], iy[ok], col[ok]
        stamp(buf, ix, iy, col, rad)
