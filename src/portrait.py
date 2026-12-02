import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .config import WARM

BAYER = np.array(
    [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
    np.float32,
) / 16.0


def background_mask(im):
    """True where the pixel is (probably) background. Flood-fills from the borders."""
    small = im.copy()
    small.thumbnail((320, 320))
    small = small.filter(ImageFilter.GaussianBlur(1.5))
    w, h = small.size
    marker = (1, 254, 3)
    seeds = []
    for k in range(0, 9):
        f = k / 8
        seeds += [(int(f * (w - 1)), 0), (int(f * (w - 1)), h - 1), (0, int(f * (h - 1))), (w - 1, int(f * (h - 1)))]
    for sd in seeds:
        if small.getpixel(sd) != marker:
            ImageDraw.floodfill(small, sd, marker, thresh=48)
    arr = np.asarray(small)
    bg = np.all(arr == np.array(marker), axis=-1)
    m = Image.fromarray((~bg * 255).astype(np.uint8))           # foreground
    m = m.filter(ImageFilter.MedianFilter(5))
    m = m.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))   # close holes
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))   # remove specks
    return m  # 'L' image, 255 = subject


def hex_lattice(w, h, s):
    dy = s * 0.8660254
    nj, ni = int(h / dy) + 1, int(w / s) + 2
    jj, ii = np.meshgrid(np.arange(nj), np.arange(ni), indexing="ij")
    X = ii * s + (jj % 2) * s * 0.5
    Y = jj * dy
    ok = (X < w - 1) & (Y < h - 1)
    return X[ok], Y[ok], ii[ok], jj[ok]


def build_portrait(path, target_n, args):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((900, 900), Image.LANCZOS)

    # --- find subject --------------------------------------------------------
    mask_img = None
    if args.bg != "keep":
        try:
            if args.bg == "ai":
                from rembg import remove  # optional, better results
                cut = remove(im)
                mask_img = cut.split()[-1]
            else:
                mask_img = background_mask(im).resize(im.size, Image.BILINEAR)
        except Exception as e:
            print(f"[!] background removal skipped ({e})")
        if mask_img is not None:
            frac = (np.asarray(mask_img) > 127).mean()
            if frac < 0.08 or frac > 0.97:
                mask_img = None
    if mask_img is not None:
        bbox = mask_img.point(lambda v: 255 if v > 127 else 0).getbbox()
        pad = int(0.03 * max(im.size))
        bbox = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
                min(im.size[0], bbox[2] + pad), min(im.size[1], bbox[3] + pad))
        im, mask_img = im.crop(bbox), mask_img.crop(bbox)
    w, h = im.size
    rgb = np.asarray(im).astype(np.float32) / 255.0
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)

    if mask_img is not None:
        mask = np.asarray(mask_img) > 127
    else:  # no clean cut-out: use a soft oval so the photo edges don't show as a rectangle
        yy, xx = np.mgrid[0:h, 0:w]
        mask = (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) <= 1.0

    # --- tone: stretch + local contrast so eyes / hair strands pop -----------------------
    lo, hi = np.percentile(lum[mask], (2, 98))
    tone = np.clip((lum - lo) / max(hi - lo, 1e-3), 0, 1)
    if args.invert:
        tone = 1 - tone
    t8 = Image.fromarray((tone * 255).astype(np.uint8))
    blur = np.asarray(t8.filter(ImageFilter.GaussianBlur(max(w, h) / 45))).astype(np.float32) / 255
    tone = np.clip(tone + 1.1 * (tone - blur), 0, 1)
    thr = np.percentile(tone[mask], args.dark_cut)

    def keep_for(s):
        X, Y, ii, jj = hex_lattice(w, h, s)
        xi, yi = X.astype(int), Y.astype(int)
        tv = tone[yi, xi]
        ok = mask[yi, xi] & (tv + (BAYER[jj % 4, ii % 4] - 0.5) * 0.35 > thr)
        return X[ok], Y[ok], tv[ok], rgb[yi[ok], xi[ok]]

    lo_s, hi_s = 1.0, float(max(w, h))
    for _ in range(28):  # find lattice spacing that gives ~target_n drones
        mid = (lo_s + hi_s) / 2
        if len(keep_for(mid)[0]) > target_n:
            lo_s = mid
        else:
            hi_s = mid
    s_img = hi_s
    X, Y, tv, col = keep_for(s_img)

    PH = 1.18  # world height of the portrait (screen width == 1.0)
    sc = min(PH / h, 0.90 / w)
    x = (X - w / 2) * sc
    y = -(Y - h / 2) * sc
    x -= (x.max() + x.min()) / 2
    y -= (y.max() + y.min()) / 2
    y += 0.03
    # gentle 3-D relief: head bulges toward the camera, bright = slightly nearer
    rx = x / max(np.abs(x).max(), 1e-3)
    ry = y / max(np.abs(y).max(), 1e-3)
    z = -(0.11 * np.sqrt(np.clip(1 - 0.55 * rx ** 2 - 0.35 * ry ** 2, 0, 1)) + 0.035 * tv)
    pts = np.stack([x, y, z], 1).astype(np.float32)

    # colours
    if args.color == "photo":
        c = col / np.maximum(col.max(1, keepdims=True), 0.35)
        c = 0.65 * c + 0.35 * WARM
    elif args.color == "white":
        c = np.ones_like(col) * np.array([1.0, 0.97, 0.92], np.float32)
    else:
        c = np.ones_like(col) * WARM
    bri = 0.45 + 0.55 * np.clip(tv, 0, 1)
    return pts, c.astype(np.float32), bri.astype(np.float32), s_img * sc


def text_points(text, spacing, y_center, max_w=0.86, height=0.085):
    fonts = [
        "DejaVuSans-Bold.ttf",
        "arialbd.ttf",
        "Arial Bold.ttf",
        "Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    font = None
    for f in fonts:
        try:
            font = ImageFont.truetype(f, 200)
            break
        except Exception:
            pass
    if font is None:
        font = ImageFont.load_default()
    img = Image.new("L", (3000, 360), 0)
    ImageDraw.Draw(img).text((20, 20), text, fill=255, font=font)
    bb = img.getbbox()
    if not bb:
        return np.zeros((0, 3), np.float32)
    img = img.crop(bb)
    w, h = img.size
    sc = min(height / h, max_w / w)
    X, Y, _, _ = hex_lattice(w, h, spacing / sc)
    a = np.asarray(img)
    ok = a[Y.astype(int), X.astype(int)] > 127
    X, Y = X[ok], Y[ok]
    x = (X - w / 2) * sc
    y = -(Y - h / 2) * sc + y_center
    return np.stack([x, y, np.full_like(x, -0.02)], 1).astype(np.float32)


def build_ordered_portrait(source, args):
    """Build portrait + optional sky text and sort into coherent morph bands."""
    pts, col, bri, spacing = build_portrait(source, args.drones, args)
    if getattr(args, "text", None):
        tp = text_points(args.text, spacing, y_center=pts[:, 1].min() - 0.075)
        if len(tp):
            tcol = np.tile(np.array([0.85, 0.75, 1.0], np.float32), (len(tp), 1))
            pts = np.concatenate([pts, tp])
            col = np.concatenate([col, tcol])
            bri = np.concatenate([bri, np.full(len(tp), 0.95, np.float32)])

    n = len(pts)
    nb = max(20, int(math.sqrt(n) * 0.8))
    band = np.floor((pts[:, 1].max() - pts[:, 1]) / (np.ptp(pts[:, 1]) + 1e-6) * (nb - 1e-3)).astype(int)
    order = np.lexsort((pts[:, 0], band))
    return pts[order], col[order], bri[order]

