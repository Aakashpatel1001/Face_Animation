import math
import numpy as np

from .config import (
    CAM_D,
    T_FACE_FORMED,
    T_FACE_START,
    T_LAUNCH,
    T_SPHERE_FORMED,
    T_SPHERE_START,
    WARM,
)
from .fireworks import Fireworks
from .portrait import build_ordered_portrait
from .utils import sstep, stamp


class Show:
    def __init__(self, pg, W, H, photo, args):
        self.pg, self.W, self.H, self.args = pg, W, H, args
        self.U = min(W, H * 9 / 16)  # world unit (screen width in portrait mode)
        self.rng = np.random.default_rng(args.seed)
        rng = self.rng

        self.face, self.face_col, self.face_bri = build_ordered_portrait(photo, args)
        N = len(self.face)
        self.N = N
        print(f"Points: {N}", flush=True)

        # --- sphere formation ordered to match portrait bands -------------------------
        nb = max(20, int(math.sqrt(N) * 0.8))
        i = np.arange(N) + 0.5
        phi = np.arccos(1 - 2 * i / N)
        th = math.pi * (1 + 5 ** 0.5) * i
        sph = np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], 1)
        sband = np.floor((1 - sph[:, 1]) / 2 * (nb - 1e-3)).astype(int)
        az = np.arctan2(sph[:, 0], sph[:, 2])
        self.sph = sph[np.lexsort((az, sband))].astype(np.float32)

        # --- other formations ----------------------------------------------------------------
        self.ground = np.stack([rng.uniform(-0.5, 0.5, N), np.full(N, -0.80) + rng.uniform(0, 0.02, N),
                                rng.uniform(-0.25, 0.5, N)], 1).astype(np.float32)
        d = rng.normal(size=(N, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        v0 = d * (rng.random((N, 1)) ** (1 / 3)) * np.array([0.52, 0.50, 0.36])
        self.v_r = np.hypot(v0[:, 0], v0[:, 2]).astype(np.float32)
        self.v_th = np.arctan2(v0[:, 2], v0[:, 0]).astype(np.float32)
        self.v_y = v0[:, 1].astype(np.float32)
        self.phase = rng.uniform(0, 2 * np.pi, N).astype(np.float32)

        self.delay_launch = rng.random(N).astype(np.float32)
        self.delay_sphere = rng.random(N).astype(np.float32)
        ynorm = (self.face[:, 1].max() - self.face[:, 1]) / (np.ptp(self.face[:, 1]) + 1e-6)
        self.delay_face = (0.72 * ynorm + 0.28 * rng.random(N)).astype(np.float32)
        self.arc_launch = (rng.normal(size=(N, 3)) * 0.05).astype(np.float32)
        self.arc_sphere = (rng.normal(size=(N, 3)) * 0.18).astype(np.float32)
        self.arc_face = (rng.normal(size=(N, 3)) * 0.22).astype(np.float32)

        hue = rng.random(N)
        self.swarm_col = self.hsv(hue, 0.38, 1.0)
        self.swarm_col[rng.random(N) < 0.4] = np.array([0.80, 0.90, 1.0], np.float32)

        # --- rendering buffers ----------------------------------------------------------------
        self.rad = max(1, int(round(self.U / 720 * 1.1)))
        self.trail_d = np.zeros((W, H, 3), np.uint8)
        self.trail_f = np.zeros((W, H, 3), np.uint8)
        self.lut_d = (np.arange(256) * 0.70).astype(np.uint8)
        self.lut_f = (np.arange(256) * 0.90).astype(np.uint8)
        self.fw = Fireworks(W, H, np.random.default_rng(args.seed + 1), self.U)
        self.make_background()
        self.stars_t = rng.uniform(0, 6.28, len(self.stars)).astype(np.float32)

    # ---- helpers -------------------------------------------------------------------------------
    @staticmethod
    def hsv(h, s, v):
        h6 = (h % 1.0) * 6
        i = h6.astype(int) % 6
        f = h6 - np.floor(h6)
        p, q, t_ = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
        out = np.zeros((len(h), 3), np.float32)
        for k, (r, g, b) in enumerate([(v, t_, p), (q, v, p), (p, v, t_), (p, q, v), (t_, p, v), (v, p, q)]):
            sel = i == k
            out[sel, 0] = np.broadcast_to(r, h.shape)[sel]
            out[sel, 1] = np.broadcast_to(g, h.shape)[sel]
            out[sel, 2] = np.broadcast_to(b, h.shape)[sel]
        return out

    def make_background(self):
        pg, W, H, rng = self.pg, self.W, self.H, self.rng
        y = np.linspace(0, 1, H, dtype=np.float32)[None, :, None]
        top, mid, low = np.array([3, 4, 12]), np.array([8, 7, 24]), np.array([34, 14, 58])
        g = np.where(y < 0.6, top + (mid - top) * (y / 0.6), mid + (low - mid) * np.clip((y - 0.6) / 0.4, 0, 1) ** 1.6)
        bg = np.broadcast_to(g, (W, H, 3)).astype(np.float32).copy()
        xx = np.linspace(-1, 1, W, dtype=np.float32)[:, None, None]
        yy = np.linspace(-1, 1, H, dtype=np.float32)[None, :, None]
        bg *= (1 - 0.35 * np.clip(xx ** 2 + yy ** 2 - 0.4, 0, 1))  # vignette
        self.bg = pg.surfarray.make_surface(np.clip(bg, 0, 255).astype(np.uint8))
        # skyline (drawn on top of the drones so they launch from "behind" the city)
        sky = pg.Surface((W, H), pg.SRCALPHA)
        x, base = 0, int(H * 0.965)
        while x < W:
            bw = int(rng.uniform(0.035, 0.09) * W)
            bh = int(rng.uniform(0.012, 0.055) * H)
            pg.draw.rect(sky, (2, 2, 6, 255), (x, base - bh, bw, H - base + bh))
            for wy in range(base - bh + 6, base - 4, max(6, int(H * 0.008))):
                for wx in range(x + 4, x + bw - 4, max(6, int(W * 0.012))):
                    if rng.random() < 0.12:
                        pg.draw.rect(sky, (255, 200, 120, 190), (wx, wy, max(1, W // 360), max(1, W // 360)))
            x += bw + int(rng.uniform(0, 0.01) * W)
        pg.draw.rect(sky, (2, 2, 6, 255), (0, base + int(H * 0.012), W, H))
        self.skyline = sky
        n = int(W * H / 5200)
        self.stars = np.stack([rng.uniform(2, W - 2, n), rng.uniform(2, H * 0.78, n)], 1).astype(int)
        self.star_b = rng.uniform(25, 120, n).astype(np.float32)

    # ---- drone motion -----------------------------------------------------------------------------
    def vortex(self, t):
        om = 0.55 / (0.22 + self.v_r)
        th = self.v_th + om * t
        c = np.array([0.12 * math.sin(0.5 * t), 0.06 * math.sin(0.37 * t) + 0.02, 0.0], np.float32)
        return np.stack([self.v_r * np.cos(th), self.v_y + 0.04 * np.sin(1.7 * t + self.phase),
                         self.v_r * np.sin(th)], 1) + c

    def sphere(self, t):
        R = 0.355 * (1 + 0.012 * math.sin(2.2 * t))
        a, tl = 0.75 * t, 0.32
        ca, sa, ct, st = math.cos(a), math.sin(a), math.cos(tl), math.sin(tl)
        p = self.sph
        x, z = p[:, 0] * ca + p[:, 2] * sa, -p[:, 0] * sa + p[:, 2] * ca
        y = p[:, 1]
        y2, z2 = y * ct - z * st, y * st + z * ct
        return np.stack([x, y2, z2], 1) * R + np.array([0, 0.03, 0], np.float32)

    @staticmethod
    def blend(A, B, u, delay, arc, span=0.6):
        e = sstep((u - delay * span) / (1 - span))
        return A + (B - A) * e[:, None] + arc * np.sin(np.pi * e)[:, None], e

    def positions(self, t):
        if t < T_LAUNCH:
            P, _ = self.blend(self.ground, self.vortex(t), t / T_LAUNCH, self.delay_launch, self.arc_launch, 0.7)
        elif t < T_SPHERE_START:
            P = self.vortex(t)
        elif t < T_SPHERE_FORMED:
            P, _ = self.blend(self.vortex(t), self.sphere(t), (t - T_SPHERE_START) / (T_SPHERE_FORMED - T_SPHERE_START),
                              self.delay_sphere, self.arc_sphere)
        elif t < T_FACE_START:
            P = self.sphere(t)
        elif t < T_FACE_FORMED:
            P, _ = self.blend(self.sphere(t), self.face, (t - T_FACE_START) / (T_FACE_FORMED - T_FACE_START),
                              self.delay_face, self.arc_face, 0.65)
        else:
            P = self.face + 0.0015 * np.stack([np.sin(2 * t + self.phase), np.cos(2.3 * t + self.phase * 2),
                                              np.zeros(self.N)], 1)
        return P

    # ---- one frame ------------------------------------------------------------------------------------
    def render(self, t, dt):
        pg, W, H, U = self.pg, self.W, self.H, self.U
        P = self.positions(t)

        # camera sway once the portrait is forming
        sway = sstep((t - T_FACE_START - 1.5) / 4.0)
        yaw = 0.17 * math.sin(0.55 * (t - T_FACE_START)) * sway + 0.05 * math.sin(0.4 * t)
        pitch = 0.04 * math.sin(0.43 * t) * sway
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        x = P[:, 0] * cy_ + P[:, 2] * sy_
        z = -P[:, 0] * sy_ + P[:, 2] * cy_
        y = P[:, 1] * math.cos(pitch) - z * math.sin(pitch)
        z = P[:, 1] * math.sin(pitch) + z * math.cos(pitch)
        k = CAM_D / (CAM_D + z)
        sx, sy = W * 0.5 + x * k * U, H * 0.47 - y * k * U

        # colour / brightness
        ww = sstep((t - 7.5) / 2.5)
        tw = sstep((t - T_FACE_START - 1.0) / (T_FACE_FORMED - T_FACE_START))
        c = self.swarm_col + (WARM - self.swarm_col) * ww
        c = c + (self.face_col - c) * tw
        bri = 1.0 + (self.face_bri - 1.0) * tw
        bri = bri * (0.86 + 0.14 * np.sin(t * 6.0 + self.phase * 3))
        bri = bri * (1 - 0.40 * np.clip((z + 0.4) / 0.8, 0, 1))        # far = dimmer
        launch_fade = np.clip(t / 0.6, 0, 1)
        if t > T_FACE_FORMED:
            wy = 0.75 - ((t - T_FACE_FORMED) % 5.5) * 0.42              # shimmer sweeping down the face
            bri = bri * (1 + 0.32 * np.exp(-((P[:, 1] - wy) / 0.09) ** 2))
        col = np.clip(c * bri[:, None] * 255 * launch_fade, 0, 255).astype(np.uint8)

        # draw drones (far first so near ones win)
        ix, iy = sx.astype(np.int32), sy.astype(np.int32)
        r = self.rad
        ok = (ix > r) & (ix < W - r - 1) & (iy > r) & (iy < H - r - 1)
        order = np.argsort(-z[ok])
        ixo, iyo, colo = ix[ok][order], iy[ok][order], col[ok][order]
        dots = np.zeros((W, H, 3), np.uint8)
        stamp(dots, ixo, iyo, colo, r)

        # fireworks + stars
        self.fw.update(t, dt)
        fwb = np.zeros((W, H, 3), np.uint8)
        self.fw.draw(fwb, r)
        tw_s = (0.55 + 0.45 * np.sin(t * 2.0 + self.stars_t)) * self.star_b
        sc = np.stack([tw_s, tw_s, tw_s * 1.1], 1).clip(0, 255).astype(np.uint8)
        fwb[self.stars[:, 0], self.stars[:, 1]] = np.maximum(fwb[self.stars[:, 0], self.stars[:, 1]], sc)

        self.trail_d = np.maximum(self.lut_d[self.trail_d], dots)
        self.trail_f = np.maximum(self.lut_f[self.trail_f], fwb)
        comp = np.maximum(self.trail_d, self.trail_f)

        # compose with bloom
        layer = pg.surfarray.make_surface(comp)
        out = self.bg.copy()
        out.blit(layer, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        for div, gain in ((5, 125), (14, 150)):
            sm = pg.transform.smoothscale(layer, (max(2, W // div), max(2, H // div)))
            bg_ = pg.transform.smoothscale(sm, (W, H))
            bg_.fill((gain, gain, gain), special_flags=pg.BLEND_RGB_MULT)
            out.blit(bg_, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        out.blit(self.skyline, (0, 0))
        return out
