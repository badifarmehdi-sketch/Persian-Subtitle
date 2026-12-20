#!/usr/bin/env python3
"""Build the 25-second 'Black Knight' narrator promo.

An illustrated courier of 2071 - hooded, masked, amber visor glowing - speaks
the Persian synopsis of Black Knight. Narration comes from Piper (reusing the
same script as make_talking.py) and its voice envelope drives the mouth grille,
visor light, eyes and the ambient soundtrack.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from make_talking import (
    CAPTION_TOP, END_MIN, FPS, GAP, GOLD, H, HAVE_RAQM, INTRO, MUTED, PAD, ROOT,
    SEGMENTS, TOTAL, W, WHITE, caption_layer, ease_out, latin_line,
    load_font, make_overlay, paste_alpha, read_wav_mono, rtl_line, rule_layer,
    smoothstep, synth_core_narration, synth_mix,
)

FONT_BOLD = ROOT / "scripts" / "promo" / "fonts" / "Vazirmatn-Bold.ttf"
FONT_MEDIUM = ROOT / "scripts" / "promo" / "fonts" / "Vazirmatn-Medium.ttf"

# Palette for the toxic 2071 night.
AMBER = (255, 172, 96)
EMBER = (238, 118, 64)
CYAN = (104, 196, 214)
STEEL_HI = (104, 108, 114)
STEEL_LO = (32, 34, 40)
DARK = (11, 12, 16)

# Layout.
HEAD_X, HEAD_Y = 300, 360
HEAD_W, HEAD_H = 480, 560
BODY_X, BODY_Y = 100, 812
BODY_W, BODY_H = 880, 560
MOUTH_ORIGIN_HEAD = (168, 340)
MOUTH_SIZE = (144, 144)
VISOR_ORIGIN_HEAD = (102, 170)
VISOR_SIZE = (280, 120)
CAP_TOP = 1430
BRAND_Y = 1852

# Eyes blink at these moments.
BLINKS = (4.9, 13.1, 19.7)
BLINK_HALF = 0.075


# ---- drawing helpers --------------------------------------------------------


def new_layer(size: tuple[int, int]) -> Image.Image:
    return Image.new("RGBA", size, (0, 0, 0, 0))


def _aa_polygon_mask(size: tuple[int, int], pts: list[tuple[float, float]]) -> Image.Image:
    w, h = size
    scale = 2
    mask = Image.new("L", (w * scale, h * scale), 0)
    ImageDraw.Draw(mask).polygon([(x * scale, y * scale) for x, y in pts], fill=255)
    return mask.resize(size, Image.Resampling.LANCZOS)


def _aa_round_mask(size: tuple[int, int], box: tuple[int, int, int, int], radius: int) -> Image.Image:
    w, h = size
    scale = 2
    mask = Image.new("L", (w * scale, h * scale), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        tuple(v * scale for v in box), radius=radius * scale, fill=255
    )
    return mask.resize(size, Image.Resampling.LANCZOS)


def grad_poly(size: tuple[int, int], pts: list[tuple[float, float]],
              top: tuple[int, int, int], bottom: tuple[int, int, int],
              alpha: int = 255, blur: float = 0.0) -> Image.Image:
    w, h = size
    mask = _aa_polygon_mask(size, pts)
    if alpha < 255:
        mask = mask.point([int(v * alpha / 255) for v in range(256)])
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    col = (np.array(top, np.float32) * (1.0 - yy) + np.array(bottom, np.float32) * yy)
    arr = np.broadcast_to(col, (h, w, 3)).copy()
    layer = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    layer.putalpha(mask)
    if blur:
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
    return layer


def grad_round(size: tuple[int, int], box: tuple[int, int, int, int], radius: int,
               top: tuple[int, int, int], bottom: tuple[int, int, int],
               alpha: int = 255, blur: float = 0.0) -> Image.Image:
    w, h = size
    mask = _aa_round_mask(size, box, radius)
    if alpha < 255:
        mask = mask.point([int(v * alpha / 255) for v in range(256)])
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    col = (np.array(top, np.float32) * (1.0 - yy) + np.array(bottom, np.float32) * yy)
    arr = np.broadcast_to(col, (h, w, 3)).copy()
    layer = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    layer.putalpha(mask)
    if blur:
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
    return layer


def flat_poly(size: tuple[int, int], pts: list[tuple[float, float]],
              color: tuple[int, int, int], alpha: int = 255) -> Image.Image:
    layer = new_layer(size)
    ImageDraw.Draw(layer).polygon(
        pts, fill=color + (alpha,)
    )
    return layer


def flat_round(size: tuple[int, int], box: tuple[int, int, int, int], radius: int,
               color: tuple[int, int, int], alpha: int = 255,
               outline: tuple[int, int, int] | None = None,
               width: int = 1) -> Image.Image:
    layer = new_layer(size)
    kw = {}
    if outline is not None:
        kw = {"outline": outline + (alpha,), "width": width}
    ImageDraw.Draw(layer).rounded_rectangle(
        box, radius=radius, fill=color + (alpha,), **kw
    )
    return layer


def line_layer(size: tuple[int, int], pts: list[tuple[float, float]],
               color: tuple[int, int, int], width: int = 2,
               alpha: int = 255) -> Image.Image:
    layer = new_layer(size)
    ImageDraw.Draw(layer).line(pts, fill=color + (alpha,), width=width, joint="curve")
    return layer


def ellipse_layer(size: tuple[int, int], box: tuple[int, int, int, int],
                  color: tuple[int, int, int], alpha: int = 255,
                  blur: float = 0.0) -> Image.Image:
    layer = new_layer(size)
    ImageDraw.Draw(layer).ellipse(box, fill=color + (alpha,))
    if blur:
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
    return layer


# ---- background -------------------------------------------------------------


HORIZON = 1120


def make_background() -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # sky gradient down to the horizon, dark ground below it
    sky_stops = [
        (0.00, (4, 8, 14)),
        (0.34, (15, 27, 35)),
        (0.68, (55, 50, 48)),
        (0.90, (142, 88, 56)),
        (1.00, (214, 132, 76)),
    ]
    t = np.clip(yy / HORIZON, 0.0, 1.0)
    arr = np.zeros((H, W, 3), dtype=np.float32)
    for (t0, c0), (t1, c1) in zip(sky_stops, sky_stops[1:]):
        sel = (t >= t0) & (t <= t1)
        f = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)[..., None]
        col = np.array(c0, np.float32) * (1.0 - f) + np.array(c1, np.float32) * f
        arr = np.where(sel[..., None], col, arr)

    ground_t = np.clip((yy - HORIZON) / (H - HORIZON), 0.0, 1.0)[..., None]
    ground = np.array((32, 25, 21), np.float32) * (1.0 - ground_t) + np.array((7, 8, 11), np.float32) * ground_t
    arr = np.where((yy > HORIZON)[..., None], ground, arr)

    # low smoggy sun
    sx, sy = 862.0, 776.0
    dx, dy = (xx - sx) / 250.0, (yy - sy) / 220.0
    glow = np.exp(-(dx * dx + dy * dy))
    arr += np.array((255, 142, 72), np.float32) * glow[..., None] * 0.46
    core = np.exp(-(((xx - sx) / 78.0) ** 2 + ((yy - sy) / 78.0) ** 2))
    arr += np.array((255, 226, 184), np.float32) * core[..., None] * 0.72

    # warm horizon smog
    band = np.exp(-((yy - 1080.0) / 150.0) ** 2)
    arr += np.array((226, 124, 72), np.float32) * band[..., None] * 0.24

    np.clip(arr, 0.0, 255.0, out=arr)
    bg = Image.fromarray(arr.astype(np.uint8), "RGB")

    # ---- skyline layers ----
    rng = np.random.default_rng(2071)
    city = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(city)

    def skyline(color: tuple[int, int, int], alpha: int, height_range: tuple[int, int],
                width_range: tuple[int, int], gap_range: tuple[int, int],
                lights: int, broken: float) -> None:
        x = -20
        while x < W + 20:
            bw = int(rng.integers(width_range[0], width_range[1]))
            bh = int(rng.integers(height_range[0], height_range[1]))
            top = HORIZON - bh
            d.rectangle((x, top, x + bw, HORIZON + 26), fill=color + (alpha,))
            if rng.random() < broken:
                # broken roofline
                d.polygon(
                    [(x, top), (x + bw, top), (x + bw, top + 12),
                     (x + bw * 0.62, top + 5), (x + bw * 0.40, top + 15),
                     (x, top + 8)],
                    fill=color + (alpha,),
                )
            if rng.random() < 0.35:
                ax = x + bw * rng.uniform(0.2, 0.8)
                d.line((ax, top, ax, top - rng.integers(18, 64)),
                       fill=color + (alpha,), width=2)
            for _ in range(int(rng.integers(0, lights + 1))):
                wx = x + int(rng.integers(4, max(5, bw - 4)))
                wy = top + int(rng.integers(10, max(11, bh - 8)))
                c = (214, 142, 80, 130) if rng.random() < 0.72 else (96, 178, 196, 110)
                d.rectangle((wx, wy, wx + 2, wy + 3), fill=c)
            x += bw + int(rng.integers(gap_range[0], gap_range[1]))

    skyline((38, 42, 47), 255, (80, 250), (24, 68), (4, 20), 2, 0.25)
    skyline((21, 25, 31), 255, (140, 430), (46, 128), (8, 34), 4, 0.4)
    skyline((10, 12, 17), 255, (180, 540), (70, 170), (12, 44), 5, 0.5)

    # two landmark towers
    d.rectangle((96, 780, 148, HORIZON + 20), fill=(13, 17, 22, 255))
    d.polygon([(96, 800), (122, 742), (148, 800)], fill=(13, 17, 22, 255))
    d.line((122, 742, 122, 700), fill=(13, 17, 22, 255), width=3)
    d.ellipse((117, 692, 127, 702), fill=(255, 92, 64, 220))
    d.rectangle((926, 852, 982, HORIZON + 20), fill=(11, 14, 19, 255))
    d.polygon([(926, 872), (950, 820), (982, 866)], fill=(11, 14, 19, 255))
    d.line((950, 820, 950, 776), fill=(11, 14, 19, 255), width=3)
    d.ellipse((945, 768, 955, 778), fill=(100, 214, 232, 210))

    # warn lights and distant fires
    for _ in range(16):
        lx = int(rng.integers(10, W - 10))
        ly = int(rng.integers(HORIZON - 330, HORIZON - 40))
        c = (255, 110, 70, 120) if rng.random() < 0.7 else (110, 210, 230, 100)
        d.rectangle((lx, ly, lx + 3, ly + 3), fill=c)
    for _ in range(7):
        fx = int(rng.integers(20, W - 20))
        fy = int(rng.integers(HORIZON - 170, HORIZON - 20))
        d.ellipse((fx - 3, fy - 3, fx + 3, fy + 3), fill=(255, 150, 80, 150))

    bg = Image.alpha_composite(bg.convert("RGBA"), city).convert("RGB")

    # ---- smog band over the skyline ----
    yy2, xx2 = np.mgrid[0:H, 0:W].astype(np.float32)
    smog_alpha = np.exp(-((yy2 - 1082.0) / 92.0) ** 2) * 110.0
    smog_alpha += np.clip((yy2 - 1000.0) / 300.0, 0.0, 1.0) * 30.0
    smog = np.zeros((H, W, 4), dtype=np.uint8)
    smog[..., 0] = 214
    smog[..., 1] = 126
    smog[..., 2] = 76
    smog[..., 3] = np.clip(smog_alpha, 0.0, 255.0).astype(np.uint8)
    bg = Image.alpha_composite(bg.convert("RGBA"), Image.fromarray(smog, "RGBA")).convert("RGB")

    # ---- rim light and vignette ----
    vignette = make_overlay()
    bg = Image.alpha_composite(bg.convert("RGBA"), vignette).convert("RGB")
    return bg


def make_haze_strips() -> tuple[Image.Image, Image.Image]:
    rng = np.random.default_rng(7001)
    strips: list[Image.Image] = []

    def haze_strip(w: int, h: int, color: tuple[int, int, int], max_alpha: float,
                   scale: int) -> Image.Image:
        small = rng.random((max(4, h // scale), max(4, w // scale))).astype(np.float32)
        small = np.clip((small - 0.35) / 0.65, 0.0, 1.0) ** 1.6
        arr = np.asarray(
            Image.fromarray((small * 255).astype(np.uint8), "L").resize(
                (w, h), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        ) / 255.0
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = color[0]
        rgba[..., 1] = color[1]
        rgba[..., 2] = color[2]
        rgba[..., 3] = (arr * max_alpha).astype(np.uint8)
        return Image.fromarray(rgba, "RGBA")

    strips.append(haze_strip(2160, 560, (226, 140, 80), 100, 16))
    strips.append(haze_strip(2160, 460, (90, 150, 168), 70, 16))
    return strips[0], strips[1]


# ---- character --------------------------------------------------------------


def make_character() -> dict:
    sprites: dict[str, Image.Image] = {}

    # ---- body ----
    body = new_layer((BODY_W, BODY_H))
    body = Image.alpha_composite(body, grad_poly(
        (BODY_W, BODY_H),
        [(12, 560), (48, 462), (120, 340), (220, 226), (338, 138),
         (388, 66), (492, 66), (542, 138), (650, 226), (756, 340),
         (832, 462), (868, 560)],
        (44, 38, 33), (12, 12, 16),
    ))
    # inner neck / shirt
    body = Image.alpha_composite(body, grad_poly(
        (BODY_W, BODY_H),
        [(360, 120), (520, 120), (548, 560), (332, 560)],
        (24, 27, 32), (13, 15, 18),
    ))
    # high collar behind the helmet
    body = Image.alpha_composite(body, grad_round(
        (BODY_W, BODY_H), (326, 26, 554, 250), 54,
        (34, 30, 28), (18, 17, 18),
    ))
    # lapels
    body = Image.alpha_composite(body, grad_poly(
        (BODY_W, BODY_H),
        [(372, 96), (298, 230), (326, 420), (414, 282), (430, 128)],
        (62, 49, 38), (31, 25, 22),
    ))
    body = Image.alpha_composite(body, grad_poly(
        (BODY_W, BODY_H),
        [(498, 96), (572, 230), (544, 420), (456, 282), (440, 128)],
        (46, 37, 30), (24, 20, 18),
    ))
    # zip and seam
    body = Image.alpha_composite(body, line_layer(
        (BODY_W, BODY_H), [(440, 150), (440, 560)], (10, 10, 12), 5, 230
    ))
    # shoulder seams
    body = Image.alpha_composite(body, line_layer(
        (BODY_W, BODY_H), [(220, 232), (208, 420)], (16, 14, 14), 3, 170
    ))
    body = Image.alpha_composite(body, line_layer(
        (BODY_W, BODY_H), [(650, 232), (662, 420)], (16, 14, 14), 3, 170
    ))
    # oxygen strap
    body = Image.alpha_composite(body, flat_poly(
        (BODY_W, BODY_H),
        [(340, 150), (372, 138), (624, 512), (592, 530)],
        (58, 40, 27), 255,
    ))
    body = Image.alpha_composite(body, flat_round(
        (BODY_W, BODY_H), (486, 344, 520, 374), 6, (210, 160, 90), 230
    ))
    # badge on the left chest
    body = Image.alpha_composite(body, flat_poly(
        (BODY_W, BODY_H),
        [(312, 292), (338, 274), (364, 292), (356, 346), (338, 366),
         (320, 346)],
        (20, 18, 16), 255,
    ))
    body = Image.alpha_composite(body, flat_poly(
        (BODY_W, BODY_H),
        [(317, 298), (338, 284), (359, 298), (352, 340), (338, 357),
         (324, 340)],
        (198, 150, 82), 255,
    ))
    bk = latin_line("BK", 22, (22, 18, 14), tracking=2)
    body.alpha_composite(bk, (338 - bk.width // 2, 318 - bk.height // 2))
    # O2 gauge on the right chest
    body = Image.alpha_composite(body, flat_round(
        (BODY_W, BODY_H), (540, 280, 640, 356), 10, (17, 19, 23), 255,
        outline=(116, 92, 56), width=2,
    ))
    o2 = latin_line("O2", 16, (226, 178, 106), tracking=1, font_path=FONT_MEDIUM)
    body.alpha_composite(o2, (590 - o2.width // 2, 296 - o2.height // 2))
    # right warm rim light, left cool rim light
    body = Image.alpha_composite(body, line_layer(
        (BODY_W, BODY_H),
        [(390, 72), (540, 142), (646, 228), (754, 342), (830, 464)],
        (232, 144, 82), 4, 130,
    ))
    body = Image.alpha_composite(body, line_layer(
        (BODY_W, BODY_H),
        [(386, 76), (340, 142), (224, 230), (124, 344), (54, 466)],
        (92, 166, 184), 3, 95,
    ))
    sprites["body"] = body

    # ---- head ----
    head = new_layer((HEAD_W, HEAD_H))
    # hood
    head = Image.alpha_composite(head, grad_poly(
        (HEAD_W, HEAD_H),
        [(240, 4), (302, 14), (358, 48), (396, 108), (412, 196),
         (404, 292), (382, 378), (342, 442), (292, 486), (240, 500),
         (188, 486), (138, 442), (98, 378), (76, 292), (68, 196),
         (84, 108), (122, 48), (178, 14)],
        (48, 41, 35), (14, 14, 18),
    ))
    # hood inner rim
    head = Image.alpha_composite(head, flat_poly(
        (HEAD_W, HEAD_H),
        [(240, 36), (294, 46), (340, 76), (370, 128), (382, 202),
         (376, 286), (358, 360), (324, 414), (282, 450), (240, 462),
         (198, 450), (156, 414), (122, 360), (104, 286), (98, 202),
         (110, 128), (140, 76), (186, 46)],
        (9, 10, 13), 255,
    ))
    # hood seams and fold shadows
    head = Image.alpha_composite(head, line_layer(
        (HEAD_W, HEAD_H), [(182, 22), (128, 112), (98, 240)], (8, 9, 12), 3, 180
    ))
    head = Image.alpha_composite(head, line_layer(
        (HEAD_W, HEAD_H), [(300, 22), (356, 112), (388, 240)], (8, 9, 12), 3, 180
    ))
    head = Image.alpha_composite(head, line_layer(
        (HEAD_W, HEAD_H), [(240, 12), (240, 42)], (10, 10, 13), 4, 210
    ))
    # faceplate, beveled
    head = Image.alpha_composite(head, grad_poly(
        (HEAD_W, HEAD_H),
        [(240, 70), (294, 84), (324, 136), (334, 228), (328, 326),
         (308, 398), (276, 442), (240, 454), (204, 442), (172, 398),
         (152, 326), (146, 228), (156, 136), (186, 84)],
        (98, 100, 105), (34, 36, 40),
    ))
    head = Image.alpha_composite(head, grad_poly(
        (HEAD_W, HEAD_H),
        [(240, 88), (284, 100), (308, 144), (316, 224), (310, 314),
         (293, 378), (266, 416), (240, 426), (214, 416), (187, 378),
         (170, 314), (164, 224), (172, 144), (196, 100)],
        (72, 74, 79), (28, 30, 34),
    ))
    # faceplate highlight edges
    head = Image.alpha_composite(head, line_layer(
        (HEAD_W, HEAD_H),
        [(168, 142), (158, 228), (164, 324), (190, 390)],
        (90, 166, 184), 3, 90,
    ))
    head = Image.alpha_composite(head, line_layer(
        (HEAD_W, HEAD_H),
        [(312, 142), (322, 228), (316, 324), (290, 390)],
        (238, 152, 86), 3, 115,
    ))
    # forehead diamond
    head = Image.alpha_composite(head, grad_poly(
        (HEAD_W, HEAD_H),
        [(240, 102), (260, 122), (240, 152), (220, 122)],
        (245, 196, 118), (146, 100, 56),
    ))
    head = Image.alpha_composite(head, flat_poly(
        (HEAD_W, HEAD_H),
        [(240, 112), (250, 122), (240, 140), (230, 122)],
        (255, 230, 180), 190,
    ))
    # visor dark glass
    head = Image.alpha_composite(head, flat_poly(
        (HEAD_W, HEAD_H),
        [(112, 190), (364, 182), (372, 262), (120, 274)],
        (4, 7, 10), 255,
    ))
    head = Image.alpha_composite(head, line_layer(
        (HEAD_W, HEAD_H),
        [(112, 190), (364, 182), (372, 262), (120, 274), (112, 190)],
        (132, 100, 62), 3, 210,
    ))
    # respirator mouth housing
    head = Image.alpha_composite(head, grad_round(
        (HEAD_W, HEAD_H), (150, 310, 330, 518), 30,
        (56, 58, 63), (26, 28, 32),
    ))
    head = Image.alpha_composite(head, flat_round(
        (HEAD_W, HEAD_H), (150, 310, 330, 518), 30, (18, 20, 24), 0,
        outline=(112, 88, 54), width=2,
    ))
    # side filters
    for cx in (146, 334):
        head = Image.alpha_composite(head, ellipse_layer(
            (HEAD_W, HEAD_H), (cx - 26, 386, cx + 26, 438), (20, 22, 26), 255
        ))
        head = Image.alpha_composite(head, ellipse_layer(
            (HEAD_W, HEAD_H), (cx - 17, 395, cx + 17, 429), (46, 48, 54), 255
        ))
        head = Image.alpha_composite(head, ellipse_layer(
            (HEAD_W, HEAD_H), (cx - 8, 404, cx + 8, 420), (6, 8, 10), 255
        ))
    # mouth cavity
    head = Image.alpha_composite(head, flat_round(
        (HEAD_W, HEAD_H), (176, 352, 304, 472), 20, (2, 4, 6), 255
    ))
    sprites["head"] = head

    # slats for the mouth grille
    slat = new_layer((124, 22))
    slat = Image.alpha_composite(slat, grad_round(
        (124, 22), (0, 0, 124, 22), 10, (112, 114, 119), (48, 50, 55)
    ))
    slat = Image.alpha_composite(slat, line_layer(
        (124, 22), [(10, 11), (114, 11)], (20, 22, 26), 2, 190
    ))
    slat = Image.alpha_composite(slat, line_layer(
        (124, 22), [(8, 4), (116, 4)], (150, 152, 158), 2, 100
    ))
    sprites["slat"] = slat

    # visor glow
    visor_glow = new_layer(VISOR_SIZE)
    mask = _aa_polygon_mask(
        VISOR_SIZE,
        [(112 - 102, 190 - 170), (364 - 102, 182 - 170),
         (372 - 102, 262 - 170), (120 - 102, 274 - 170)],
    )
    vw, vh = VISOR_SIZE
    yy = np.linspace(0.0, 1.0, vh, dtype=np.float32)[:, None, None]
    col = np.array((255, 162, 86), np.float32) * (1.0 - yy * 0.35) + np.array((150, 70, 40), np.float32) * (yy * 0.35)
    arr = np.broadcast_to(col, (vh, vw, 3)).copy()
    glow = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    glow.putalpha(mask.point([int(v * 0.82) for v in range(256)]))
    sprites["visor_glow"] = glow.filter(ImageFilter.GaussianBlur(2.5))

    # glowing eyes
    eyes = new_layer(VISOR_SIZE)
    eyes = Image.alpha_composite(eyes, grad_poly(
        VISOR_SIZE,
        [(158 - 102, 222 - 170), (210 - 102, 214 - 170),
         (214 - 102, 236 - 170), (162 - 102, 244 - 170)],
        (255, 224, 176), (255, 152, 82),
    ))
    eyes = Image.alpha_composite(eyes, grad_poly(
        VISOR_SIZE,
        [(322 - 102, 214 - 170), (270 - 102, 222 - 170),
         (266 - 102, 244 - 170), (318 - 102, 236 - 170)],
        (255, 224, 176), (255, 152, 82),
    ))
    sprites["eyes"] = eyes

    # mouth glow (lit cavity)
    mouth_glow = new_layer(MOUTH_SIZE)
    mw, mh = MOUTH_SIZE
    mask = _aa_round_mask(MOUTH_SIZE, (8, 12, 136, 132), 20)
    yy = np.linspace(0.0, 1.0, mh, dtype=np.float32)[:, None, None]
    col = np.array((255, 190, 110), np.float32) * (1.0 - yy) + np.array((124, 58, 30), np.float32) * yy
    arr = np.broadcast_to(col, (mh, mw, 3)).copy()
    glow = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    glow.putalpha(mask)
    sprites["mouth_glow"] = glow.filter(ImageFilter.GaussianBlur(3))

    # aura behind the courier
    aura = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    yya, xxa = np.mgrid[0:H, 0:W].astype(np.float32)
    d2 = ((xxa - 540.0) / 540.0) ** 2 + ((yya - 860.0) / 520.0) ** 2
    al = np.exp(-d2 * 1.4) * 72.0
    ar = np.zeros((H, W, 4), dtype=np.uint8)
    ar[..., 0] = 255
    ar[..., 1] = 140
    ar[..., 2] = 72
    ar[..., 3] = np.clip(al, 0, 255).astype(np.uint8)
    sprites["aura"] = Image.fromarray(ar, "RGBA")

    return sprites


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
            level += (target - level) * 0.46
        else:
            level += (target - level) * 0.16
        env[frame] = min(1.0, level)
    return env


def blink_amount(t: float) -> float:
    value = 1.0
    for when in BLINKS:
        d = abs(t - when)
        if d < BLINK_HALF:
            value = min(value, smoothstep(d / BLINK_HALF))
    return value


def build_text_layers() -> dict:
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


def compose(voice_model: Path, out_dir: Path) -> None:
    workdir = out_dir / "work"
    workdir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "black-knight-narrator-25s.mp4"
    preview_path = out_dir / "preview-sheet.jpg"

    print("synthesizing narration...", flush=True)
    narration = synth_core_narration(voice_model, workdir)
    timings = narration["timings"]
    speech_end = narration["speech_end"]
    print(f"  speech ends at {speech_end:.2f}s", flush=True)

    print("synthesizing soundtrack...", flush=True)
    mix_wav = workdir / "mix.wav"
    synth_mix(narration["narration44"], speech_end, mix_wav)

    print("building scene layers...", flush=True)
    bg = make_background()
    haze_warm, haze_cool = make_haze_strips()
    char = make_character()
    text = build_text_layers()
    env = make_voice_envelope(narration["narration44"])

    captions = []
    for index, (start, end, caption) in enumerate(timings):
        layer = caption_layer(caption)
        show_start = max(0.0, start - 0.10) if index == 0 else (timings[index - 1][1] + start) / 2.0
        show_end = end + 0.05 if index == len(timings) - 1 else (end + timings[index + 1][0]) / 2.0
        captions.append((layer, show_start, show_end))

    rng = np.random.default_rng(2071)
    dust = [
        {
            "x": rng.uniform(0.0, 1.0), "y": rng.uniform(0.0, 1.0),
            "s": rng.uniform(0.006, 0.024), "r": rng.uniform(0.8, 2.8),
            "a": rng.uniform(26, 88), "ph": rng.uniform(0.0, 6.28),
            "warm": rng.uniform(0.0, 1.0), "front": rng.random() < 0.25,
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
            "-vf", f"fade=t=in:st=0:d=0.5,fade=t=out:st={TOTAL - 0.6:.2f}:d=0.6",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-t", f"{TOTAL}", "-movflags", "+faststart",
            str(out_video),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None

    for index in range(total_frames):
        t = index / FPS
        frame = bg.copy().convert("RGBA")

        # scrolling toxic haze
        wx = int((t * 7.0) % 1080)
        frame.alpha_composite(haze_warm.crop((wx, 0, wx + W, 560)), (0, 700))
        cx = int((t * -5.5) % 1080)
        frame.alpha_composite(haze_cool.crop((cx, 0, cx + W, 460)), (0, 160))

        # warm aura behind the character
        pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * 0.16 * t)
        amb = float(env[index])
        paste_alpha(frame, char["aura"], 0, 0, 0.55 + 0.20 * pulse + 0.18 * amb)

        # body breathing
        body_dy = int(round(2.0 * math.sin(2.0 * math.pi * 0.20 * t)))
        frame.alpha_composite(char["body"], (BODY_X, BODY_Y + body_dy))

        # head bob + speech nod
        head_dx = int(round(2.5 * math.sin(2.0 * math.pi * 0.13 * t)))
        head_dy = int(round(-2.5 * math.sin(2.0 * math.pi * 0.17 * t)))
        head_dy += int(round(5.0 * amb + 2.0 * amb * math.sin(2.0 * math.pi * 1.3 * t)))
        frame.alpha_composite(char["head"], (HEAD_X + head_dx, HEAD_Y + head_dy))

        hx, hy = HEAD_X + head_dx, HEAD_Y + head_dy

        # visor glow, eye light and blink
        visor_alpha = 0.38 + 0.22 * pulse + 0.34 * amb
        paste_alpha(
            frame, char["visor_glow"],
            hx + VISOR_ORIGIN_HEAD[0], hy + VISOR_ORIGIN_HEAD[1], visor_alpha,
        )
        blink = blink_amount(t)
        eyes_alpha = (0.62 + 0.38 * amb) * blink
        paste_alpha(
            frame, char["eyes"],
            hx + VISOR_ORIGIN_HEAD[0], hy + VISOR_ORIGIN_HEAD[1], eyes_alpha,
        )

        # mouth layer: glow, voice bars and moving grille slats
        mouth = Image.new("RGBA", MOUTH_SIZE, (0, 0, 0, 0))
        mouth.alpha_composite(char["mouth_glow"].copy(), (0, 0))
        glow_alpha = 0.14 + 0.86 * amb
        if glow_alpha < 0.98:
            lut = [int(v * glow_alpha) for v in range(256)]
            alpha = char["mouth_glow"].getchannel("A").point(lut)
            glow_layer = char["mouth_glow"].copy()
            glow_layer.putalpha(alpha)
            mouth = Image.new("RGBA", MOUTH_SIZE, (0, 0, 0, 0))
            mouth.alpha_composite(glow_layer, (0, 0))
        else:
            mouth = Image.new("RGBA", MOUTH_SIZE, (0, 0, 0, 0))
            mouth.alpha_composite(char["mouth_glow"], (0, 0))
        bars = ImageDraw.Draw(mouth)
        for j, bx in enumerate((54, 70, 86)):
            height = int(14 + 42 * amb) + int(7 * math.sin(2.0 * math.pi * 2.6 * t + j * 2.1))
            height = max(4, min(92, height))
            bx0 = bx - 4
            by0 = 66 - height // 2
            bars.rounded_rectangle(
                (bx0, by0, bx0 + 8, by0 + height), radius=4,
                fill=(255, 204, 126, int(90 + 150 * amb)),
            )
        mid_y = 54 + int(round(7.0 * amb))
        bot_y = 82 + int(round(20.0 * amb))
        mouth.alpha_composite(char["slat"], (10, 26))
        mouth.alpha_composite(char["slat"], (10, mid_y))
        mouth.alpha_composite(char["slat"], (10, bot_y))
        frame.alpha_composite(
            mouth,
            (hx + MOUTH_ORIGIN_HEAD[0], hy + MOUTH_ORIGIN_HEAD[1]),
        )

        # floating dust and embers
        dust_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dd = ImageDraw.Draw(dust_layer)
        for p in dust:
            py = (p["y"] - p["s"] * t) % 1.0
            px = p["x"] + 0.011 * math.sin(2.0 * math.pi * 0.10 * t + p["ph"])
            x, y, r = int(px * W), int(py * H), p["r"]
            if p["warm"] > 0.62:
                color = (238, 146, 78, int(p["a"] * (0.75 + 0.25 * math.sin(2.0 * math.pi * 0.7 * t + p["ph"]))))
            else:
                color = (136, 190, 210, int(p["a"] * 0.75))
            dd.ellipse((x - r, y - r, x + r, y + r), fill=color)
        frame.alpha_composite(dust_layer)

        # title block
        title_alpha = smoothstep((t - 0.25) / 0.7)
        if title_alpha > 0.0:
            for key, cy in (("year", 128), ("title", 192), ("rule", 248),
                            ("title_fa", 292)):
                layer = text[key]
                y = cy - layer.height // 2 - int((1.0 - title_alpha) * 16)
                paste_alpha(frame, layer, (W - layer.width) // 2, y, title_alpha)

        # captions
        for layer, show_start, show_end in captions:
            if show_start <= t <= show_end:
                fade = min(
                    ease_out((t - show_start) / 0.14),
                    ease_out((show_end - t) / 0.14),
                )
                paste_alpha(frame, text["cap_rule"], (W - text["cap_rule"].width) // 2, CAP_TOP - 22 - PAD, fade)
                paste_alpha(
                    frame, layer, (W - layer.width) // 2,
                    CAP_TOP - PAD + int((1.0 - fade) * 12), fade,
                )
                break

        # end card
        end_alpha = smoothstep((t - (speech_end + 0.10)) / 0.45)
        if end_alpha > 0.0:
            frame = Image.blend(frame.convert("RGB"), veil, 0.76 * end_alpha).convert("RGBA")
            for key, cy in (("end_title", 770), ("end_rule", 874),
                            ("end_fa", 950), ("end_year", 1030)):
                layer = text[key]
                y = cy - layer.height // 2 + int((1.0 - end_alpha) * 24)
                paste_alpha(frame, layer, (W - layer.width) // 2, y, end_alpha)

        brand = text["brand"]
        paste_alpha(frame, brand, (W - brand.width) // 2, BRAND_Y - brand.height // 2, 0.85)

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
        raise SystemExit("ffmpeg failed while encoding the narrator video")

    tw, th = 300, 533
    sheet = Image.new("RGB", (3 * tw, 3 * th), (10, 8, 9))
    sd = ImageDraw.Draw(sheet)
    font = load_font(FONT_MEDIUM, 22)
    for i, (stamp, img) in enumerate(previews[:9]):
        x, y = (i % 3) * tw, (i // 3) * th
        sheet.paste(img.resize((tw, th), Image.Resampling.LANCZOS), (x, y))
        sd.rectangle((x + 8, y + 8, x + 86, y + 42), fill=(0, 0, 0))
        sd.text((x + 14, y + 12), f"{stamp:.1f}s", font=font, fill=(255, 235, 200))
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
