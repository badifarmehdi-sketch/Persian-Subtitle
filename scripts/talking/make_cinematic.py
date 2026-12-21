#!/usr/bin/env python3
"""Build the seated 'Black Knight' cinematic promo.

The narrator - a dark-haired, blue-eyed man in a black T-shirt with light
stubble - sits in a leather armchair in a cinema hall, with a glowing screen,
red curtains and rows of velvet seats behind him. Piper narrates the Persian
Black Knight synopsis; the voice envelope drives his mouth, eyes and head.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from make_talking import (
    END_MIN, FPS, GAP, GOLD, H, INTRO, MUTED, PAD, ROOT, SEGMENTS, TOTAL, W,
    WHITE, caption_layer, ease_out, latin_line, make_overlay, paste_alpha,
    read_wav_mono, rtl_line, smoothstep, synth_core_narration, synth_mix,
)

FONT_BOLD = ROOT / "scripts" / "promo" / "fonts" / "Vazirmatn-Bold.ttf"
FONT_MEDIUM = ROOT / "scripts" / "promo" / "fonts" / "Vazirmatn-Medium.ttf"

AMBER = (255, 182, 106)
EMBER = (238, 118, 64)
CYAN = (104, 196, 214)

CAP_TOP = 1520
BRAND_Y = 1852

HEAD_X, HEAD_Y = 390, 292
BODY_ORIGIN = (220, 570)
BODY_CROP = (220, 570, 860, 1500)

BLINKS = (4.8, 12.9, 19.4)
BLINK_HALF = 0.07


# ---- drawing helpers --------------------------------------------------------


def new_layer(size: tuple[int, int] = (W, H)) -> Image.Image:
    return Image.new("RGBA", size, (0, 0, 0, 0))


def _clip(base_size: tuple[int, int], x0: float, y0: float,
          x1: float, y1: float) -> tuple[int, int, int, int]:
    bw, bh = base_size
    x0i = max(0, int(math.floor(x0)))
    y0i = max(0, int(math.floor(y0)))
    x1i = min(bw, int(math.ceil(x1)))
    y1i = min(bh, int(math.ceil(y1)))
    return x0i, y0i, x1i, y1i


def grad_poly(base: Image.Image, pts: list[tuple[float, float]],
              top: tuple[int, int, int], bottom: tuple[int, int, int],
              alpha: int = 255, blur: float = 0.0) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0, x1, y1 = _clip(base.size, min(xs) - 6, min(ys) - 6,
                           max(xs) + 6, max(ys) + 6)
    w, h = x1 - x0, y1 - y0
    if w <= 1 or h <= 1:
        return
    s = 2
    mask = Image.new("L", (w * s, h * s), 0)
    ImageDraw.Draw(mask).polygon(
        [((x - x0) * s, (y - y0) * s) for x, y in pts], fill=255
    )
    mask = mask.resize((w, h), Image.Resampling.LANCZOS)
    if alpha < 255:
        mask = mask.point([int(v * alpha / 255) for v in range(256)])
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    col = (np.array(top, np.float32) * (1.0 - yy)
           + np.array(bottom, np.float32) * yy)
    arr = np.broadcast_to(col, (h, w, 3)).copy()
    layer = Image.fromarray(
        np.clip(arr, 0, 255).astype(np.uint8), "RGB"
    ).convert("RGBA")
    layer.putalpha(mask)
    if blur:
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
    base.alpha_composite(layer, (x0, y0))


def grad_round(base: Image.Image, box: tuple[float, float, float, float],
               radius: int, top: tuple[int, int, int],
               bottom: tuple[int, int, int], alpha: int = 255,
               outline: tuple[int, int, int] | None = None,
               outline_alpha: int = 255, width: int = 2,
               blur: float = 0.0) -> None:
    x0, y0, x1, y1 = _clip(base.size, *box)
    w, h = x1 - x0, y1 - y0
    if w <= 1 or h <= 1:
        return
    s = 2
    mask = Image.new("L", (w * s, h * s), 0)
    bx0, by0 = (box[0] - x0) * s, (box[1] - y0) * s
    bx1, by1 = (box[2] - x0) * s, (box[3] - y0) * s
    bx0, by0 = max(0, bx0), max(0, by0)
    bx1, by1 = min(w * s, bx1), min(h * s, by1)
    if bx1 > bx0 and by1 > by0:
        ImageDraw.Draw(mask).rounded_rectangle(
            (bx0, by0, bx1, by1), radius=max(1, radius * s), fill=255
        )
    mask = mask.resize((w, h), Image.Resampling.LANCZOS)
    if alpha < 255:
        mask = mask.point([int(v * alpha / 255) for v in range(256)])
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    col = (np.array(top, np.float32) * (1.0 - yy)
           + np.array(bottom, np.float32) * yy)
    arr = np.broadcast_to(col, (h, w, 3)).copy()
    layer = Image.fromarray(
        np.clip(arr, 0, 255).astype(np.uint8), "RGB"
    ).convert("RGBA")
    layer.putalpha(mask)
    if blur:
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
    base.alpha_composite(layer, (x0, y0))
    if outline is not None:
        ol = Image.new("L", (w * s, h * s), 0)
        if bx1 > bx0 and by1 > by0:
            ImageDraw.Draw(ol).rounded_rectangle(
                (bx0, by0, bx1, by1), radius=max(1, radius * s),
                outline=255, width=max(1, width * s),
            )
        ol = ol.resize((w, h), Image.Resampling.LANCZOS)
        if outline_alpha < 255:
            ol = ol.point([int(v * outline_alpha / 255) for v in range(256)])
        oimg = Image.new("RGBA", (w, h), outline + (255,))
        oimg.putalpha(ol)
        base.alpha_composite(oimg, (x0, y0))


def flat_poly(base: Image.Image, pts: list[tuple[float, float]],
              color: tuple[int, int, int], alpha: int = 255,
              blur: float = 0.0) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0, x1, y1 = _clip(base.size, min(xs) - 6, min(ys) - 6,
                           max(xs) + 6, max(ys) + 6)
    w, h = x1 - x0, y1 - y0
    if w <= 1 or h <= 1:
        return
    s = 2
    mask = Image.new("L", (w * s, h * s), 0)
    ImageDraw.Draw(mask).polygon(
        [((x - x0) * s, (y - y0) * s) for x, y in pts], fill=255
    )
    mask = mask.resize((w, h), Image.Resampling.LANCZOS)
    if alpha < 255:
        mask = mask.point([int(v * alpha / 255) for v in range(256)])
    img = Image.new("RGBA", (w, h), color + (255,))
    img.putalpha(mask)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    base.alpha_composite(img, (x0, y0))


def flat_round(base: Image.Image, box: tuple[float, float, float, float],
               radius: int, color: tuple[int, int, int], alpha: int = 255,
               outline: tuple[int, int, int] | None = None,
               outline_alpha: int = 255, width: int = 2,
               blur: float = 0.0) -> None:
    x0, y0, x1, y1 = _clip(base.size, *box)
    w, h = x1 - x0, y1 - y0
    if w <= 1 or h <= 1:
        return
    s = 2
    bx0, by0 = max(0, (box[0] - x0) * s), max(0, (box[1] - y0) * s)
    bx1, by1 = min(w * s, (box[2] - x0) * s), min(h * s, (box[3] - y0) * s)
    if bx1 <= bx0 or by1 <= by0:
        return
    mask = Image.new("L", (w * s, h * s), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (bx0, by0, bx1, by1), radius=max(1, radius * s), fill=255
    )
    mask = mask.resize((w, h), Image.Resampling.LANCZOS)
    if alpha < 255:
        mask = mask.point([int(v * alpha / 255) for v in range(256)])
    img = Image.new("RGBA", (w, h), color + (255,))
    img.putalpha(mask)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    base.alpha_composite(img, (x0, y0))
    if outline is not None:
        ol = Image.new("L", (w * s, h * s), 0)
        ImageDraw.Draw(ol).rounded_rectangle(
            (bx0, by0, bx1, by1), radius=max(1, radius * s),
            outline=255, width=max(1, width * s),
        )
        ol = ol.resize((w, h), Image.Resampling.LANCZOS)
        if outline_alpha < 255:
            ol = ol.point([int(v * outline_alpha / 255) for v in range(256)])
        oimg = Image.new("RGBA", (w, h), outline + (255,))
        oimg.putalpha(ol)
        base.alpha_composite(oimg, (x0, y0))


def flat_ellipse(base: Image.Image, box: tuple[float, float, float, float],
                 color: tuple[int, int, int], alpha: int = 255,
                 blur: float = 0.0) -> None:
    x0, y0, x1, y1 = _clip(base.size, *box)
    w, h = x1 - x0, y1 - y0
    if w <= 1 or h <= 1:
        return
    s = 2
    bx0, by0 = max(0, (box[0] - x0) * s), max(0, (box[1] - y0) * s)
    bx1, by1 = min(w * s, (box[2] - x0) * s), min(h * s, (box[3] - y0) * s)
    if bx1 <= bx0 or by1 <= by0:
        return
    mask = Image.new("L", (w * s, h * s), 0)
    ImageDraw.Draw(mask).ellipse((bx0, by0, bx1, by1), fill=255)
    mask = mask.resize((w, h), Image.Resampling.LANCZOS)
    if alpha < 255:
        mask = mask.point([int(v * alpha / 255) for v in range(256)])
    img = Image.new("RGBA", (w, h), color + (255,))
    img.putalpha(mask)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    base.alpha_composite(img, (x0, y0))


def stroke(base: Image.Image, pts: list[tuple[float, float]],
           color: tuple[int, int, int], width: int = 4, alpha: int = 255,
           blur: float = 0.0) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = width * 2 + 4
    x0, y0, x1, y1 = _clip(base.size, min(xs) - pad, min(ys) - pad,
                           max(xs) + pad, max(ys) + pad)
    w, h = x1 - x0, y1 - y0
    if w <= 1 or h <= 1:
        return
    s = 2
    mask = Image.new("L", (w * s, h * s), 0)
    ImageDraw.Draw(mask).line(
        [((x - x0) * s, (y - y0) * s) for x, y in pts],
        fill=255, width=max(1, width * s), joint="curve",
    )
    mask = mask.resize((w, h), Image.Resampling.LANCZOS)
    if alpha < 255:
        mask = mask.point([int(v * alpha / 255) for v in range(256)])
    img = Image.new("RGBA", (w, h), color + (255,))
    img.putalpha(mask)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    base.alpha_composite(img, (x0, y0))


def radial_glow(base: Image.Image, cx: float, cy: float, rx: float, ry: float,
                color: tuple[int, int, int], alpha: int = 120,
                power: float = 1.8) -> None:
    x0, y0, x1, y1 = _clip(base.size, cx - rx, cy - ry, cx + rx, cy + ry)
    w, h = x1 - x0, y1 - y0
    if w <= 1 or h <= 1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    a = np.clip(np.exp(-d * 1.5), 0.0, 1.0) ** power * alpha
    img = Image.new("RGBA", (w, h), color + (255,))
    img.putalpha(Image.fromarray(a.astype(np.uint8), "L"))
    base.alpha_composite(img, (x0, y0))


def mirror_pts(pts: list[tuple[float, float]], cx: float = 540.0) -> list[tuple[float, float]]:
    return [(2 * cx - x, y) for x, y in pts]


# ---- background -------------------------------------------------------------


def build_background() -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # wall and floor gradients
    ty = np.clip(yy / 1180.0, 0.0, 1.0)[..., None]
    arr = (np.array((9, 6, 8), np.float32) * (1.0 - ty)
           + np.array((34, 14, 18), np.float32) * ty)
    fg = np.clip((yy - 1260.0) / 660.0, 0.0, 1.0)[..., None]
    arr = np.where(
        (yy > 1260.0)[..., None],
        np.array((30, 10, 13), np.float32) * (1.0 - fg)
        + np.array((6, 5, 8), np.float32) * fg,
        arr,
    )
    gl = np.exp(-(((xx - 540.0) / 560.0) ** 2 + ((yy - 520.0) / 460.0) ** 2))
    arr += np.array((122, 82, 54), np.float32) * gl[..., None] * 0.20
    np.clip(arr, 0, 255, out=arr)
    bg = Image.fromarray(arr.astype(np.uint8), "RGB").convert("RGBA")

    # ceiling down-lights
    for lx in (250, 370, 490, 590, 710, 830):
        radial_glow(bg, lx, 92, 28, 22, (255, 198, 128), 90)
        flat_ellipse(bg, (lx - 5, 88, lx + 5, 96), (255, 226, 184), 230)

    # screen frame and screen
    grad_round(bg, (58, 210, 1022, 904), 20, (62, 42, 30), (20, 14, 14),
               outline=(154, 112, 64), outline_alpha=180, width=3)
    grad_poly(bg, [(92, 246), (988, 246), (988, 864), (92, 864)],
              (202, 186, 158), (104, 90, 74))
    # soft screen light
    sx = np.clip(xx, 92, 988)
    sy = np.clip(yy, 246, 864)
    smask = ((xx >= 92) & (xx <= 988) & (yy >= 246) & (yy <= 864))
    sglow = np.exp(-(((sx - 540.0) / 420.0) ** 2
                     + ((sy - 520.0) / 300.0) ** 2))
    salpha = np.where(smask, np.clip(sglow, 0.0, 1.0) * 128.0, 0.0)
    s_over = np.zeros((H, W, 4), dtype=np.uint8)
    s_over[..., 0] = 255
    s_over[..., 1] = 228
    s_over[..., 2] = 188
    s_over[..., 3] = salpha.astype(np.uint8)
    bg.alpha_composite(Image.fromarray(s_over, "RGBA"))

    # old film scratches and specks on the screen
    rng = np.random.default_rng(2071)
    for _ in range(26):
        x = int(rng.integers(100, 980))
        y1 = int(rng.integers(250, 760))
        y2 = min(860, y1 + int(rng.integers(30, 320)))
        col = (30, 24, 18) if rng.random() < 0.55 else (250, 240, 214)
        stroke(bg, [(x, y1), (x + int(rng.integers(-4, 5)), y2)],
               col, 1, int(rng.integers(22, 54)))
    for _ in range(70):
        px, py = int(rng.integers(96, 984)), int(rng.integers(250, 860))
        flat_ellipse(bg, (px, py, px + 2, py + 2), (26, 20, 16), 70)

    # film sprocket bars on the screen
    flat_poly(bg, [(92, 246), (988, 246), (988, 274), (92, 274)],
              (14, 11, 11), 238)
    flat_poly(bg, [(92, 836), (988, 836), (988, 864), (92, 864)],
              (14, 11, 11), 238)
    for hx in range(100, 984, 28):
        flat_round(bg, (hx + 4, 252, hx + 16, 268), 4, (166, 136, 92), 205)
        flat_round(bg, (hx + 4, 842, hx + 16, 858), 4, (166, 136, 92), 205)

    # red velvet curtains
    curtain = [(0, 0), (150, 0), (174, 80), (154, 190), (184, 300),
               (158, 420), (188, 540), (162, 660), (192, 780), (168, 880),
               (194, 930), (0, 930)]
    for flip in (False, True):
        pts = mirror_pts(curtain) if flip else curtain
        grad_poly(bg, pts, (108, 18, 26), (24, 5, 10))
        base_x = 0.0 if not flip else W
        for j in range(6):
            off = 18 + j * 29
            sx0 = base_x + off if not flip else base_x - off
            line = [(sx0 + 10 * math.sin(y * 0.018 + j * 1.1), y)
                    for y in range(-30, 940, 42)]
            stroke(bg, line, (16, 3, 7), 10, 140, blur=4)
            stroke(bg, [(x + 6, y) for x, y in line], (176, 42, 46), 5, 62, blur=3)
        # gold curtain tie
        tie = [(0, 848, 184, 890)] if not flip else [(896, 848, 1080, 890)]
        grad_round(bg, tie, 18, (198, 152, 84), (86, 60, 32),
                   outline=(58, 38, 20), width=2)
        tx = 178 if not flip else 902
        stroke(bg, [(tx, 890), (tx + (8 if not flip else -8), 960)],
               (188, 142, 78), 6, 220)
        radial_glow(bg, tx + (8 if not flip else -8), 968, 14, 14,
                    (255, 206, 130), 120)

    # cinema seat rows
    def seat_row(y_top: int, h: int, sw: int, gap: int,
                 top: tuple[int, int, int], bot: tuple[int, int, int]) -> None:
        x = -sw // 2
        while x < W + sw:
            grad_round(bg, (x, y_top, x + sw, y_top + h), int(sw * 0.24),
                       top, bot, outline=(16, 5, 8), outline_alpha=150,
                       width=2)
            # cushion top highlight
            flat_round(bg, (x + int(sw * 0.10), y_top + int(h * 0.06),
                            x + int(sw * 0.90), y_top + int(h * 0.24)),
                       int(sw * 0.16), (160, 40, 46), 65, blur=2)
            # armrest between seats
            ax = x + sw
            flat_round(bg, (ax - gap // 2, y_top + int(h * 0.70),
                            ax + gap // 2, y_top + int(h * 1.12)),
                       max(4, gap // 3), (66, 38, 28), 255)
            flat_ellipse(bg, (ax - gap // 6, y_top + int(h * 0.76),
                              ax + gap // 6, y_top + int(h * 0.86)),
                         (20, 12, 10), 230)
            x += sw + gap

    seat_row(884, 84, 104, 24, (88, 18, 24), (38, 8, 12))
    seat_row(962, 112, 148, 32, (74, 14, 20), (32, 7, 11))
    seat_row(1068, 148, 202, 42, (60, 11, 16), (26, 5, 9))
    seat_row(1210, 190, 280, 56, (46, 8, 12), (18, 4, 7))

    # carpet and aisle lights
    rad = []
    for ly in range(1400, 1900, 88):
        for lx in (34, 1046):
            radial_glow(bg, lx, ly, 26, 20, (255, 184, 110), 110)
            flat_ellipse(bg, (lx - 4, ly - 3, lx + 4, ly + 3),
                         (255, 218, 168), 235)
            rad.append((lx, ly))

    # light shafts from the screen and ceiling
    beams = new_layer()
    def shaft(poly: list[tuple[float, float]], max_alpha: float,
              color: tuple[int, int, int]) -> None:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x0, y0, x1, y1 = _clip((W, H), min(xs), min(ys), max(xs), max(ys))
        w, h = x1 - x0, y1 - y0
        if w <= 1 or h <= 1:
            return
        s = 2
        mask = Image.new("L", (w * s, h * s), 0)
        ImageDraw.Draw(mask).polygon(
            [((x - x0) * s, (y - y0) * s) for x, y in poly], fill=255
        )
        mask = mask.resize((w, h), Image.Resampling.LANCZOS)
        yy2 = np.linspace(y0, y1, h, dtype=np.float32)[:, None]
        a = np.clip(1.0 - (yy2 - y0) / max(1.0, h), 0.0, 1.0) ** 1.5 * max_alpha
        am = np.asarray(mask, dtype=np.float32) / 255.0
        out_a = (a * am).astype(np.uint8)
        img = Image.new("RGBA", (w, h), color + (255,))
        img.putalpha(Image.fromarray(out_a, "L"))
        img = img.filter(ImageFilter.GaussianBlur(22))
        beams.alpha_composite(img, (x0, y0))

    shaft([(120, 240), (960, 240), (W, 1600), (0, 1600)], 30.0, (255, 204, 144))
    shaft([(30, -20), (190, -20), (540, 1480), (300, 1480)], 26.0, (255, 200, 136))
    shaft([(890, -20), (1050, -20), (780, 1480), (540, 1480)], 26.0, (255, 200, 136))
    bg.alpha_composite(beams)

    # atmospheric haze strips across the floor
    haze = new_layer()
    yy3 = np.linspace(0.0, 1.0, 420, dtype=np.float32)[:, None, None]
    for i in range(2):
        strip = Image.new("RGBA", (W * 2, 420), (0, 0, 0, 0))
        a = (np.exp(-((yy3 - 0.5) * 4.0) ** 2)
             * np.linspace(0.0, 1.0, W * 2, dtype=np.float32)[None, :, None]
             * (28.0 if i == 0 else 20.0))
        arr_h = np.zeros((420, W * 2, 4), dtype=np.uint8)
        arr_h[..., 0] = 255
        arr_h[..., 1] = 202
        arr_h[..., 2] = 150
        arr_h[..., 3] = np.broadcast_to(a, (420, W * 2)).astype(np.uint8)
        strip = Image.fromarray(arr_h, "RGBA").filter(ImageFilter.GaussianBlur(18))
        haze.alpha_composite(strip, (0, 1260 if i == 0 else 1380))
    bg.alpha_composite(haze)

    # vignette and title/caption dark bands
    bg.alpha_composite(make_overlay())
    return bg


# ---- chair ------------------------------------------------------------------


def build_chair() -> Image.Image:
    ch = new_layer()

    # floor shadow
    flat_ellipse(ch, (190, 1424, 890, 1524), (0, 0, 0), 140, blur=20)

    # high leather backrest
    grad_round(ch, (266, 498, 814, 1092), 68, (82, 52, 36), (20, 15, 15))
    grad_round(ch, (292, 524, 788, 1066), 56, (64, 38, 30), (14, 11, 12))
    grad_round(ch, (316, 560, 764, 1040), 48, (48, 28, 22), (12, 10, 11))
    # tufting buttons and seams
    for bx in (382, 460, 540, 620, 698):
        for by in (628, 764, 900):
            flat_ellipse(ch, (bx - 7, by - 5, bx + 7, by + 7), (28, 17, 14), 255)
            flat_ellipse(ch, (bx - 3, by - 3, bx + 4, by + 3), (112, 74, 48), 180)
    for sx in (420, 540, 660):
        stroke(ch, [(sx, 564), (sx, 1040)], (22, 14, 12), 3, 150, blur=1)
    # gold nailheads along the outer rim
    for by in range(570, 1060, 42):
        for bx in (276, 804):
            flat_ellipse(ch, (bx - 4, by - 4, bx + 4, by + 4),
                         (196, 152, 86), 205)
    for bx in range(306, 780, 42):
        flat_ellipse(ch, (bx - 4, 508, bx + 4, 516), (196, 152, 86), 190)

    # armrests
    grad_round(ch, (184, 918, 344, 1004), 40, (122, 84, 56), (38, 27, 22),
               outline=(182, 140, 82), outline_alpha=140, width=2)
    grad_round(ch, (736, 918, 896, 1004), 40, (122, 84, 56), (38, 27, 22),
               outline=(182, 140, 82), outline_alpha=140, width=2)
    flat_round(ch, (204, 926, 324, 950), 12, (164, 116, 76), 100, blur=2)
    flat_round(ch, (756, 926, 876, 950), 12, (164, 116, 76), 100, blur=2)
    for bx in (212, 316, 764, 868):
        flat_ellipse(ch, (bx - 4, 976, bx + 4, 984), (204, 160, 92), 210)

    # seat cushion
    grad_round(ch, (236, 1048, 844, 1140), 42, (106, 68, 48), (28, 19, 18))
    flat_round(ch, (256, 1058, 824, 1092), 18, (148, 96, 64), 85, blur=4)

    # front legs
    for lx in (242, 780):
        grad_round(ch, (lx, 1120, lx + 52, 1494), 14, (72, 48, 32), (18, 13, 12),
                   outline=(112, 80, 48), outline_alpha=90, width=2)
        flat_round(ch, (lx + 8, 1468, lx + 44, 1494), 8, (190, 148, 86), 210)
        stroke(ch, [(lx + 12, 1140), (lx + 12, 1450)], (128, 90, 54), 3, 75, blur=2)

    return ch


# ---- character --------------------------------------------------------------


def build_character() -> tuple[Image.Image, list[Image.Image], Image.Image, Image.Image]:
    b = new_layer()

    # ---- shoes ----
    shoe_pts = [(318, 1378), (420, 1364), (522, 1378), (532, 1428),
                (516, 1464), (332, 1464), (310, 1428)]
    for flip in (False, True):
        pts = mirror_pts(shoe_pts) if flip else shoe_pts
        grad_poly(b, pts, (36, 36, 40), (7, 7, 10))
        flat_ellipse(b, (336 if not flip else 606, 1420, 496 if not flip else 766, 1456),
                     (14, 14, 18), 180, blur=4)
        stroke(b, [(326 if not flip else 688, 1446), (512 if not flip else 754, 1446)],
               (12, 12, 15), 5, 235)
    # sole highlights
    stroke(b, [(318, 1452), (422, 1460), (516, 1450)], (132, 128, 122), 3, 90, blur=1)
    stroke(b, [(562, 1450), (660, 1460), (762, 1452)], (132, 128, 122), 3, 90, blur=1)

    # ---- lower legs (dark jeans) ----
    leg_pts = [(352, 1200), (498, 1200), (510, 1290), (500, 1404),
               (344, 1404), (334, 1300), (340, 1220)]
    for flip in (False, True):
        pts = mirror_pts(leg_pts) if flip else leg_pts
        grad_poly(b, pts, (38, 48, 66), (15, 20, 30))
        stroke(b, [(382 if not flip else 608, 1230), (378 if not flip else 620, 1386)],
               (86, 104, 132), 5, 70, blur=2)
        stroke(b, [(366 if not flip else 634, 1240), (372 if not flip else 628, 1392)],
               (12, 16, 24), 4, 150, blur=1)
    # knees shading
    flat_ellipse(b, (348, 1190, 510, 1258), (12, 16, 24), 95, blur=7)
    flat_ellipse(b, (570, 1190, 732, 1258), (12, 16, 24), 95, blur=7)

    # ---- hips / waist (jeans under shirt) ----
    grad_round(b, (318, 1028, 762, 1128), 34, (36, 46, 64), (15, 20, 31))

    # ---- thighs ----
    thigh_pts = [(328, 1068), (522, 1068), (534, 1140), (530, 1210),
                 (508, 1254), (366, 1254), (342, 1196), (326, 1110)]
    for flip in (False, True):
        pts = mirror_pts(thigh_pts) if flip else thigh_pts
        grad_poly(b, pts, (44, 54, 76), (17, 22, 34))
        flat_ellipse(b, (350 if not flip else 570, 1088,
                         508 if not flip else 730, 1130), (98, 116, 142), 55, blur=8)
        stroke(b, [(432 if not flip else 648, 1100), (438 if not flip else 642, 1228)],
               (74, 90, 118), 3, 80, blur=2)
        stroke(b, [(356 if not flip else 660, 1214), (506 if not flip else 600, 1220)],
               (10, 14, 21), 7, 170, blur=4)

    # ---- neck ----
    grad_poly(b, [(496, 592), (584, 592), (598, 678), (636, 722),
                  (540, 748), (444, 722), (482, 678)],
              (216, 160, 130), (146, 96, 76))
    # neck side shadows
    grad_poly(b, [(494, 594), (512, 606), (506, 724), (446, 720), (480, 680)],
              (120, 78, 60), (86, 55, 42), alpha=115, blur=3)
    grad_poly(b, [(586, 594), (568, 606), (574, 724), (634, 720), (600, 680)],
              (120, 78, 60), (86, 55, 42), alpha=115, blur=3)

    # ---- T-shirt torso ----
    torso_pts = [(486, 690), (436, 700), (366, 720), (310, 750), (286, 800),
                 (300, 870), (316, 960), (322, 1040), (330, 1062), (750, 1062),
                 (758, 1040), (764, 960), (780, 870), (794, 800), (770, 750),
                 (714, 720), (644, 700), (596, 690), (582, 724), (540, 742),
                 (498, 724)]
    grad_poly(b, torso_pts, (62, 59, 61), (16, 15, 19))
    # shirt chest folds
    for pts, col, wd, al, bl in (
        ([(330, 900), (392, 1010), (420, 1058)], (10, 10, 13), 8, 130, 4),
        ([(470, 840), (452, 960), (438, 1052)], (10, 10, 13), 6, 95, 4),
        ([(620, 820), (636, 950), (646, 1054)], (10, 10, 13), 6, 95, 4),
        ([(748, 900), (700, 1000), (682, 1058)], (10, 10, 13), 8, 130, 4),
        ([(392, 830), (446, 820), (500, 850)], (124, 118, 112), 4, 55, 4),
        ([(600, 840), (670, 826), (730, 850)], (114, 108, 102), 4, 50, 4),
    ):
        stroke(b, pts, col, wd, al, blur=bl)

    # ---- sleeves ----
    sleeve_pts = [(300, 716), (348, 736), (372, 810), (364, 878),
                  (244, 878), (242, 806), (262, 748)]
    for flip in (False, True):
        pts = mirror_pts(sleeve_pts) if flip else sleeve_pts
        grad_poly(b, pts, (58, 55, 57), (15, 14, 18))
        stroke(b, [(296 if not flip else 784, 738), (252 if not flip else 828, 800),
                   (250 if not flip else 830, 872)], (112, 106, 100), 4, 70, blur=3)
        stroke(b, [(286 if not flip else 794, 824), (322 if not flip else 758, 862)],
               (8, 8, 11), 7, 160, blur=3)

    # ---- arms and hands ----
    for flip in (False, True):
        def mp(pts):
            return mirror_pts(pts) if flip else pts

        # upper arm
        grad_poly(b, mp([(268, 874), (350, 874), (372, 930), (364, 992),
                         (338, 1008), (286, 994), (264, 940)]),
                  (218, 160, 128), (142, 94, 72))
        # forearm
        grad_poly(b, mp([(290, 986), (354, 994), (382, 1050), (380, 1096),
                         (352, 1118), (304, 1088), (288, 1034)]),
                  (216, 158, 126), (134, 88, 66))
        # arm shading and hair
        stroke(b, mp([(286, 896), (292, 1000), (314, 1080)]), (118, 76, 58), 4, 90, blur=3)
        stroke(b, mp([(306, 1020), (346, 1096)]), (92, 62, 46), 3, 70, blur=2)
        # hand resting on the thigh
        hand_x = 350 if not flip else W - 350 - 116
        grad_round(b, (hand_x, 1048, hand_x + 116, 1116), 26,
                   (212, 156, 124), (146, 96, 74))
        # fingers
        for k in range(4):
            fx = (356 if not flip else 718) + (18 if not flip else -18) * k
            stroke(b, [(fx, 1066), (fx + (8 if not flip else -8), 1106)],
                   (112, 72, 54), 3, 85, blur=2)
        # knuckle highlight
        stroke(b, mp([(364, 1058), (448, 1056)]), (242, 198, 166), 3, 60, blur=3)

    # ---- t-shirt neckline band ----
    neck_curve = [(476, 694), (496, 720), (540, 742), (584, 720), (604, 694)]
    stroke(b, neck_curve, (24, 23, 26), 18, 255)
    stroke(b, neck_curve, (82, 77, 78), 4, 140, blur=1)
    # collar shadow
    stroke(b, [(482, 704), (504, 734), (540, 752), (576, 734), (598, 704)],
           (8, 8, 10), 5, 120, blur=3)

    # ---- warm backlight rim along shoulders and arms ----
    stroke(b, [(300, 720), (244, 774), (244, 872)], (255, 192, 122), 6, 130, blur=3)
    stroke(b, [(780, 720), (836, 774), (836, 872)], (255, 192, 122), 6, 130, blur=3)
    stroke(b, [(430, 706), (350, 728), (304, 760)], (255, 198, 132), 4, 95, blur=3)
    stroke(b, [(650, 706), (730, 728), (776, 760)], (255, 198, 132), 4, 95, blur=3)
    # cool fill on the right edges
    stroke(b, mp([(276, 890), (280, 990)]), (108, 168, 194), 4, 55, blur=4)

    cropped = b.crop(BODY_CROP)
    return cropped, [new_layer((300, 370)), new_layer((300, 370)), new_layer((140, 100))], b, None


def build_heads() -> tuple[Image.Image, Image.Image]:
    """Return (head with open eyes, eyelids layer) at 300x370."""
    h = Image.new("RGBA", (300, 370), (0, 0, 0, 0))

    # ---- hair back mass ----
    hair_pts = [
        (150, 0), (190, 3), (224, 16), (252, 42), (270, 76), (280, 114),
        (278, 150), (268, 180), (252, 196), (238, 188), (228, 172),
        (222, 150), (212, 124), (198, 102), (180, 88), (162, 82), (150, 80),
        (138, 82), (120, 88), (102, 102), (88, 124), (78, 150), (72, 172),
        (62, 188), (48, 196), (32, 180), (22, 150), (20, 114), (30, 76),
        (48, 42), (76, 16), (110, 3),
    ]
    grad_poly(h, hair_pts, (40, 35, 36), (7, 7, 10))

    # ---- ears ----
    grad_ellipse = flat_ellipse  # alias for readability
    # left and right ears
    grad_poly(h, [(38, 178), (58, 170), (66, 192), (62, 226), (50, 246),
                  (38, 238), (34, 210)], (210, 154, 126), (142, 94, 72))
    grad_poly(h, [(262, 178), (242, 170), (234, 192), (238, 226), (250, 246),
                  (262, 238), (266, 210)], (210, 154, 126), (142, 94, 72))
    grad_ellipse(h, (44, 190, 58, 234), (120, 78, 60), 100, blur=3)
    grad_ellipse(h, (242, 190, 256, 234), (120, 78, 60), 100, blur=3)

    # ---- face ----
    face_pts = [(150, 58), (193, 64), (222, 86), (240, 118), (248, 158),
                (245, 204), (232, 250), (210, 292), (184, 322), (166, 340),
                (150, 344), (134, 340), (116, 322), (90, 292), (68, 250),
                (55, 204), (52, 158), (60, 118), (78, 86), (107, 64)]
    grad_poly(h, face_pts, (238, 190, 160), (174, 120, 94))

    # side shadows
    grad_poly(h, [(54, 150), (78, 120), (84, 198), (76, 250), (54, 230),
                  (48, 192)], (138, 92, 72), (98, 62, 46), alpha=85, blur=5)
    grad_poly(h, [(246, 150), (222, 120), (216, 198), (224, 250), (246, 230),
                  (252, 192)], (138, 92, 72), (98, 62, 46), alpha=85, blur=5)
    # cheek and temple shading
    grad_poly(h, [(66, 168), (96, 150), (88, 210), (70, 236)], (150, 102, 80),
              (112, 72, 54), alpha=55, blur=6)
    grad_poly(h, [(234, 168), (204, 150), (212, 210), (230, 236)], (150, 102, 80),
              (112, 72, 54), alpha=55, blur=6)
    # forehead highlight
    flat_ellipse(h, (104, 86, 196, 136), (252, 216, 186), 52, blur=8)
    # under-eye shadows
    flat_ellipse(h, (68, 154, 124, 178), (134, 90, 68), 55, blur=5)
    flat_ellipse(h, (176, 154, 232, 178), (134, 90, 68), 55, blur=5)

    # ---- stubble ----
    grad_poly(h, [(94, 282), (118, 300), (150, 310), (182, 300),
                  (206, 282), (198, 312), (172, 338), (150, 344),
                  (128, 338), (102, 312)], (92, 70, 54), (88, 66, 52),
              alpha=65, blur=4)
    grad_poly(h, [(114, 234), (130, 228), (150, 230), (170, 228),
                  (186, 234), (176, 246), (150, 250), (124, 246)],
              (92, 68, 54), (88, 64, 50), alpha=48, blur=3)
    rng = np.random.default_rng(2023)
    for _ in range(290):
        # scatter over jaw, chin, upper lip
        if rng.random() < 0.38:
            sx = float(rng.uniform(108, 192))
            sy = float(rng.uniform(226, 250))
        else:
            sx = float(rng.uniform(92, 208))
            sy = float(rng.uniform(272, 336))
            # keep within the face taper
            if sy > 300:
                sx = 150 + (sx - 150) * max(0.55, (338 - sy) / 44)
        r = float(rng.uniform(0.6, 1.25))
        flat_ellipse(h, (sx - r, sy - r, sx + r, sy + r),
                     (48, 35, 28), int(rng.uniform(48, 88)))

    # ---- nose ----
    grad_poly(h, [(140, 150), (147, 148), (151, 180), (148, 200),
                  (142, 192), (138, 172)], (142, 98, 76), (102, 66, 50),
              alpha=85, blur=3)
    grad_poly(h, [(150, 152), (160, 152), (158, 178), (154, 194),
                  (148, 182)], (244, 204, 172), (198, 148, 120),
              alpha=95, blur=3)
    flat_ellipse(h, (136, 198, 148, 212), (78, 50, 40), 170, blur=2)
    flat_ellipse(h, (152, 198, 164, 212), (78, 50, 40), 170, blur=2)
    stroke(h, [(140, 206), (150, 210), (160, 206)], (92, 60, 46), 3, 130, blur=1)
    flat_ellipse(h, (144, 190, 156, 204), (254, 218, 188), 70, blur=2)

    # ---- eyebrows ----
    brow_l = [(74, 112), (88, 105), (112, 104), (132, 109), (136, 117),
              (122, 116), (102, 113), (86, 117)]
    for pts in (brow_l, [(300 - x, y) for x, y in brow_l]):
        grad_poly(h, pts, (30, 24, 23), (10, 9, 11))
        stroke(h, [(pts[0][0] + 8, pts[0][1] + 1), (pts[2][0], pts[2][1] + 1)],
               (92, 76, 68), 2, 70, blur=1)

    # ---- eyes ----
    def draw_eye(cx: int, cy: int, flip: bool = False) -> None:
        def mp(pts):
            return [(2 * cx - x, y) for x, y in pts] if flip else pts

        # socket shadow
        flat_ellipse(h, (cx - 32, cy - 18, cx + 32, cy + 20),
                     (122, 82, 62), 65, blur=5)
        # sclera almond
        sclera = [(cx - 27, cy), (cx - 19, cy - 9), (cx - 3, cy - 12),
                  (cx + 14, cy - 9), (cx + 25, cy - 1), (cx + 22, cy + 8),
                  (cx + 8, cy + 13), (cx - 11, cy + 12), (cx - 22, cy + 8)]
        grad_poly(h, sclera, (242, 234, 224), (206, 190, 174))
        # iris
        ix = cx + (-3 if not flip else 3)
        flat_ellipse(h, (ix - 10, cy - 11, ix + 10, cy + 12), (28, 58, 84), 255)
        flat_ellipse(h, (ix - 8, cy - 9, ix + 8, cy + 10), (86, 154, 194), 255)
        flat_ellipse(h, (ix - 5, cy - 7, ix + 5, cy + 7), (142, 206, 228), 190)
        flat_ellipse(h, (ix - 4, cy - 5, ix + 4, cy + 5), (8, 12, 16), 255)
        flat_ellipse(h, (ix - 4, cy - 6, ix - 1, cy - 3), (255, 255, 250), 230)
        # upper lash line
        upper = mp([(cx - 29, cy - 1), (cx - 19, cy - 11), (cx - 2, cy - 14),
                    (cx + 15, cy - 11), (cx + 27, cy - 2)])
        stroke(h, upper, (44, 30, 24), 4, 235, blur=0.6)
        # lower line
        lower = mp([(cx - 24, cy + 7), (cx - 8, cy + 13), (cx + 10, cy + 12),
                    (cx + 23, cy + 6)])
        stroke(h, lower, (102, 68, 52), 2, 135, blur=1)

    draw_eye(96, 142, False)
    draw_eye(204, 142, True)

    # ---- closed mouth base ----
    grad_poly(h, [(112, 239), (128, 233), (150, 235), (172, 233), (188, 239),
                  (174, 244), (150, 243), (126, 244)],
              (156, 96, 88), (122, 70, 64))
    grad_poly(h, [(114, 242), (130, 246), (150, 248), (170, 246), (186, 242),
                  (172, 254), (150, 257), (128, 254)],
              (204, 134, 124), (158, 96, 88))
    stroke(h, [(114, 242), (150, 244), (186, 242)], (76, 40, 38), 2, 220)

    # ---- front hair locks framing the forehead ----
    lock_left = [(54, 92), (86, 74), (118, 78), (98, 96), (78, 134),
                 (64, 174), (50, 180), (44, 150)]
    lock_right = [(246, 92), (214, 74), (182, 78), (202, 96), (222, 134),
                  (236, 174), (250, 180), (256, 150)]
    top_left = [(150, 78), (118, 80), (90, 102), (72, 136), (80, 150),
                (106, 126), (134, 110), (154, 94)]
    top_right = [(150, 78), (182, 80), (210, 102), (228, 136), (220, 150),
                 (194, 126), (166, 110), (146, 94)]
    for pts in (lock_left, lock_right, top_left, top_right):
        grad_poly(h, pts, (44, 39, 40), (7, 7, 10))
    # hair waves and shine
    for pts, col, wd, al, bl in (
        ([(62, 100), (90, 82), (118, 86)], (126, 108, 96), 3, 95, blur=2),
        ([(238, 100), (210, 82), (182, 86)], (116, 98, 88), 3, 85, blur=2),
        ([(102, 44), (132, 24), (166, 22)], (114, 96, 86), 4, 75, blur=3),
        ([(176, 32), (214, 40), (244, 64)], (84, 70, 64), 4, 60, blur=3),
        ([(128, 58), (156, 34), (190, 30)], (150, 130, 116), 3, 76, blur=2),
        ([(74, 130), (102, 100), (136, 84)], (70, 58, 54), 5, 90, blur=3),
        ([(226, 130), (198, 100), (164, 84)], (58, 48, 46), 5, 85, blur=3),
    ):
        stroke(h, pts, col, wd, al, blur=bl)
    # sideburns
    flat_poly(h, [(42, 166), (55, 166), (56, 204), (46, 200)], (16, 14, 16), 235)
    flat_poly(h, [(258, 166), (245, 166), (244, 204), (254, 200)], (16, 14, 16), 235)

    # ---- warm rim light on hair and face ----
    stroke(h, [(46, 104), (36, 146), (44, 182)], (255, 192, 124), 4, 105, blur=3)
    stroke(h, [(254, 104), (264, 146), (256, 182)], (255, 192, 124), 4, 105, blur=3)
    stroke(h, [(104, 34), (142, 14), (184, 16)], (255, 204, 142), 4, 80, blur=3)
    # cool fill on the right
    stroke(h, [(276, 120), (270, 164)], (108, 170, 198), 3, 55, blur=3)

    # ---- eyelids layer (closed eyes) ----
    lids = Image.new("RGBA", (300, 370), (0, 0, 0, 0))
    for cx, cy in ((96, 142), (204, 142)):
        grad_poly(lids, [(cx - 29, cy - 2), (cx - 18, cy - 13), (cx, cy - 15),
                         (cx + 18, cy - 13), (cx + 28, cy - 2), (cx + 22, cy + 9),
                         (cx + 6, cy + 14), (cx - 10, cy + 14), (cx - 24, cy + 8)],
                  (216, 168, 138), (176, 124, 98))
        stroke(lids, [(cx - 28, cy), (cx - 8, cy + 5), (cx + 12, cy + 5),
                      (cx + 27, cy)], (70, 42, 32), 3, 235, blur=0.5)
        stroke(lids, [(cx - 16, cy - 10), (cx + 2, cy - 13), (cx + 18, cy - 9)],
               (122, 84, 64), 2, 120, blur=1)

    return h, lids


# ---- dynamics ---------------------------------------------------------------


def make_voice_envelope(narration44: Path) -> np.ndarray:
    audio, sr = read_wav_mono(narration44)
    if sr != 44100:
        raise SystemExit(f"unexpected narration sample rate {sr}")
    total_frames = int(round(TOTAL * FPS))
    levels = np.zeros(total_frames, dtype=np.float32)
    for frame in range(total_frames):
        a = int(round(frame / FPS * sr))
        b = int(round((frame + 1) / FPS * sr))
        seg = audio[a:b]
        levels[frame] = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
    top = float(np.percentile(levels, 97)) or 1.0
    levels = np.clip(levels / top, 0.0, 1.0)
    env = np.zeros(total_frames, dtype=np.float32)
    level = 0.0
    for frame in range(total_frames):
        target = float(levels[frame])
        if target > level:
            level += (target - level) * 0.48
        elif target > 0.02:
            level += (target - level) * 0.22
        else:
            level += (0.0 - level) * 0.16
        env[frame] = min(1.0, level)
    return env


def blink_open(t: float) -> float:
    value = 1.0
    for when in BLINKS:
        d = abs(t - when)
        if d < BLINK_HALF:
            value = min(value, smoothstep(d / BLINK_HALF))
    return value


def draw_mouth(frame: Image.Image, x: int, y: int, env: float) -> None:
    """Draw the open mouth and lower lip moved by env on a small layer."""
    open_h = int(round(2.0 + 23.0 * env))
    layer = Image.new("RGBA", (140, 100), (0, 0, 0, 0))

    # oral cavity
    grad_poly(layer, [(34, 42), (48, 37), (70, 39), (92, 37), (106, 42),
                      (102, 48 + open_h), (86, 55 + open_h),
                      (70, 58 + open_h), (54, 55 + open_h),
                      (38, 48 + open_h)],
              (42, 12, 14), (18, 6, 8))
    # upper teeth hint
    if env > 0.18:
        flat_round(layer, (46, 46, 94, 52), 2, (226, 214, 198), 170)
    # tongue shadow
    if env > 0.2:
        flat_ellipse(layer, (56, 46 + open_h - 5, 84, 50 + open_h + 2),
                     (110, 52, 56), 150, blur=2)

    # upper lip
    grad_poly(layer, [(32, 45), (48, 39), (70, 41), (92, 39), (108, 45),
                      (94, 50), (70, 49), (46, 50)],
              (156, 96, 88), (124, 72, 66))
    # lower lip, pushed down as the mouth opens
    y0 = 48 + open_h
    grad_poly(layer, [(34, y0), (48, y0 + 5), (70, y0 + 7), (92, y0 + 5),
                      (106, y0), (92, y0 + 13), (70, y0 + 16),
                      (48, y0 + 13)],
              (202, 132, 122), (164, 100, 92))
    stroke(layer, [(32, 45), (49, 50), (70, 49), (91, 50), (108, 45)],
           (80, 42, 38), 2, 210)

    frame.alpha_composite(layer, (x, y))


# ---- text -------------------------------------------------------------------


def build_text_layers() -> dict[str, Image.Image]:
    year = rtl_line("سال ۲۰۷۱", 30, GOLD)
    title = latin_line("BLACK KNIGHT", 58, WHITE, tracking=14)
    title_fa = rtl_line("شوالیه سیاه", 44, GOLD)
    rule = rule_layer(150, 5)
    cap_rule = rule_layer(96, 4)
    brand = latin_line(
        "Persian-Subtitle  |  github.com/badifarmehdi-sketch/Persian-Subtitle",
        20, MUTED, tracking=1, font_path=FONT_MEDIUM,
    )
    end_title = latin_line("BLACK KNIGHT", 94, WHITE, tracking=18)
    end_rule = rule_layer(190, 5)
    end_fa = rtl_line("شوالیه سیاه", 62, GOLD)
    end_year = rtl_line("سال ۲۰۷۱", 30, MUTED)
    return {
        "year": year, "title": title, "title_fa": title_fa, "rule": rule,
        "cap_rule": cap_rule, "brand": brand, "end_title": end_title,
        "end_rule": end_rule, "end_fa": end_fa, "end_year": end_year,
    }


# ---- final render -----------------------------------------------------------


def compose(voice_model: Path, out_dir: Path) -> None:
    workdir = out_dir / "work"
    workdir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "black-knight-cinematic-25s.mp4"
    preview_path = out_dir / "preview-sheet.jpg"

    print("synthesizing narration...", flush=True)
    narration = synth_core_narration(voice_model, workdir)
    timings = narration["timings"]
    speech_end = narration["speech_end"]
    print(f"  speech ends at {speech_end:.2f}s", flush=True)

    print("synthesizing soundtrack...", flush=True)
    mix_wav = workdir / "mix.wav"
    synth_mix(narration["narration44"], speech_end, mix_wav)

    print("building cinema scene...", flush=True)
    bg = build_background()
    bg.alpha_composite(build_chair())

    print("building seated courier...", flush=True)
    body, _unused, _raw_body, _ = build_character()
    head, lids = build_heads()

    env = make_voice_envelope(narration["narration44"])
    text = build_text_layers()

    captions = []
    for index, (start, end, caption) in enumerate(timings):
        layer = caption_layer(caption)
        if index == 0:
            show_start = max(0.0, start - 0.10)
        else:
            show_start = (timings[index - 1][1] + start) / 2.0
        if index == len(timings) - 1:
            show_end = end + 0.05
        else:
            show_end = (end + timings[index + 1][0]) / 2.0
        captions.append((layer, show_start, show_end))

    rng = np.random.default_rng(2071)
    dust = [
        {
            "x": rng.uniform(0.0, 1.0), "y": rng.uniform(0.0, 1.0),
            "s": rng.uniform(0.006, 0.028), "r": rng.uniform(0.8, 3.0),
            "a": rng.uniform(26, 86), "ph": rng.uniform(0.0, 6.28),
            "warm": rng.random() < 0.7,
        }
        for _ in range(84)
    ]

    total_frames = int(round(TOTAL * FPS))
    preview_times = [1.4, 4.2, 7.0, 9.8, 12.6, 15.4, 18.2, 21.0, 23.8]
    preview_frames = {int(round(t * FPS)): t for t in preview_times}
    previews: list[tuple[float, Image.Image]] = []
    veil = Image.new("RGB", (W, H), (5, 8, 12))
    black = Image.new("RGB", (W, H), (0, 0, 0))

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
            "-r", str(FPS), "-i", "-", "-i", str(mix_wav),
            "-vf", (
                "noise=alls=4:allf=t+u,"
                f"fade=t=in:st=0:d=0.5,fade=t=out:st={TOTAL - 0.6:.2f}:d=0.6"
            ),
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-t", f"{TOTAL}", "-movflags", "+faststart",
            str(out_video),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None

    for index in range(total_frames):
        t = index / FPS
        level = float(env[min(total_frames - 1, index)])
        frame = bg.copy()

        # breathing body and head nod driven by the voice
        body_dy = int(round(1.3 * math.sin(2.0 * math.pi * 0.22 * t))) + int(round(1.0 * level))
        frame.alpha_composite(body, (BODY_ORIGIN[0], BODY_ORIGIN[1] + body_dy))

        head_dx = int(round(1.8 * math.sin(2.0 * math.pi * 0.12 * t)))
        head_dx += int(round(1.2 * math.sin(2.0 * math.pi * 0.55 * t) * level))
        head_dy = body_dy - int(round(2.0 * math.sin(2.0 * math.pi * 0.18 * t)))
        head_dy += int(round(4.0 * level))

        hx, hy = HEAD_X + head_dx, HEAD_Y + head_dy
        frame.alpha_composite(head, (hx, hy))

        lip_open = blink_open(t)
        if lip_open < 0.999:
            paste_alpha(frame, lids, hx, hy, 1.0 - lip_open)

        # the mouth moves with the voice
        draw_mouth(frame, hx + 80, hy + 194, level)

        # floating dust in the light
        dust_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dd = ImageDraw.Draw(dust_layer)
        for p in dust:
            py = (p["y"] - p["s"] * t) % 1.0
            px = p["x"] + 0.012 * math.sin(2.0 * math.pi * 0.10 * t + p["ph"])
            x, y, r = int(px * W), int(py * H), p["r"]
            if p["warm"]:
                c = (240, 152, 82, int(p["a"] * (0.72 + 0.28 * math.sin(2.0 * math.pi * 0.7 * t + p["ph"]))))
            else:
                c = (140, 194, 212, int(p["a"] * 0.72))
            dd.ellipse((x - r, y - r, x + r, y + r), fill=c)
        frame.alpha_composite(dust_layer)

        # title block
        title_alpha = smoothstep((t - 0.2) / 0.7)
        if title_alpha > 0.0:
            for key, cy in (("year", 82), ("title", 140), ("rule", 192),
                            ("title_fa", 236)):
                layer = text[key]
                y = cy - layer.height // 2 - int((1.0 - title_alpha) * 14)
                paste_alpha(frame, layer, (W - layer.width) // 2, y, title_alpha)

        # captions
        for layer, show_start, show_end in captions:
            if show_start <= t <= show_end:
                fade = min(
                    ease_out((t - show_start) / 0.14),
                    ease_out((show_end - t) / 0.14),
                )
                paste_alpha(frame, text["cap_rule"],
                            (W - text["cap_rule"].width) // 2,
                            CAP_TOP - 22 - PAD, fade)
                paste_alpha(
                    frame, layer, (W - layer.width) // 2,
                    CAP_TOP - PAD + int((1.0 - fade) * 12), fade,
                )
                break

        # end card
        end_alpha = smoothstep((t - (speech_end + 0.10)) / 0.45)
        if end_alpha > 0.0:
            frame = Image.blend(frame.convert("RGB"), veil, 0.76 * end_alpha).convert("RGBA")
            for key, cy in (("end_title", 760), ("end_rule", 868),
                            ("end_fa", 944), ("end_year", 1020)):
                layer = text[key]
                y = cy - layer.height // 2 + int((1.0 - end_alpha) * 24)
                paste_alpha(frame, layer, (W - layer.width) // 2, y, end_alpha)

        brand = text["brand"]
        paste_alpha(frame, brand, (W - brand.width) // 2,
                    BRAND_Y - brand.height // 2, 0.85)

        if t < 0.5:
            frame = Image.blend(black, frame.convert("RGB"), smoothstep(t / 0.5))

        rgb = frame.convert("RGB")
        if index in preview_frames:
            previews.append((preview_frames[index], rgb.copy()))
        proc.stdin.write(rgb.tobytes())
        if index % 100 == 0:
            print(f"  frame {index}/{total_frames}", flush=True)

    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed while encoding the cinematic video")

    tw, th = 300, 533
    sheet = Image.new("RGB", (3 * tw, 3 * th), (10, 8, 9))
    sd = ImageDraw.Draw(sheet)
    font = FONT_BOLD
    for i, (stamp, img) in enumerate(previews[:9]):
        x, y = (i % 3) * tw, (i // 3) * th
        sheet.paste(img.resize((tw, th), Image.Resampling.LANCZOS), (x, y))
        sd.rectangle((x + 8, y + 8, x + 86, y + 42), fill=(0, 0, 0))
        from PIL import ImageFont
        sd.text((x + 14, y + 12), f"{stamp:.1f}s",
                font=ImageFont.truetype(str(font), 22), fill=(255, 235, 200))
    sheet.save(preview_path, quality=88)
    print(f"wrote {out_video} ({out_video.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice-model", required=True)
    parser.add_argument("--out-dir", default=str(ROOT / "out" / "talking"))
    args = parser.parse_args()
    compose(Path(args.voice_model), Path(args.out_dir))


if __name__ == "__main__":
    main()
