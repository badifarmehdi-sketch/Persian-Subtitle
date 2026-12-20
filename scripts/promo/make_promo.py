#!/usr/bin/env python3
"""Render the 25-second vertical promo for Amish Affair.

Frames are drawn with Pillow - the poster as a moving backdrop, a handful of
Persian lines taken from Subtitle-Persian.srt - and piped straight into ffmpeg
together with a synthesized ambient soundtrack. The result goes to out/.
"""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, features

ROOT = Path(__file__).resolve().parents[2]
POSTER_PATH = ROOT / "amish-affair-poster.jpg"
FONT_DIR = Path(__file__).resolve().parent / "fonts"
OUT_DIR = ROOT / "out"
FONT_BOLD = FONT_DIR / "Vazirmatn-Bold.ttf"
FONT_MEDIUM = FONT_DIR / "Vazirmatn-Medium.ttf"
VIDEO_NAME = "amish-affair-promo-25s.mp4"

# ---- video format ---------------------------------------------------------
W, H = 1080, 1920
FPS = 30
DURATION = 25.0
N_FRAMES = int(round(DURATION * FPS))
BASE_W, BASE_H = 1350, 2400  # backdrop canvas, 1.25x the frame for slow zooms

# ---- timeline -------------------------------------------------------------
OPEN_DUR = 2.6
QUOTE_DUR = 2.7
TRANSITION = 0.5

# ---- palette --------------------------------------------------------------
WHITE = (247, 241, 231)
GOLD = (224, 172, 100)
MUTED = (206, 194, 180)
PAD = 56  # transparent margin around text layers, room for the drop shadow

# Lines lifted from Subtitle-Persian.srt, split for the 9:16 frame.
QUOTES = [
    ["از لحظه‌ای که دیدمت", "عاشقت شدم."],
    ["زندگی با من راحت نیست."],
    ["شوهرم، خودم،", "خانواده‌مو از دست دادم."],
    ["خدایا،", "خیلی بد گند زدم."],
    ["من فقط عاشق", "زندگیمم."],
    ["هیچ‌وقت نمی‌تونیم", "ازشون بپرسیم چرا."],
    ["دوستت دارم،", "خداحافظ."],
]

# focus_x, focus_y, blur, brightness, tint, zoom - one backdrop recipe per quote.
LOOKS = [
    (0.50, 0.30, 18, 0.64, (1.00, 0.68, 0.52), (1.02, 1.10)),
    (0.44, 0.42, 22, 0.60, (0.64, 0.78, 1.00), (1.10, 1.02)),
    (0.58, 0.36, 16, 0.62, (1.00, 0.62, 0.46), (1.02, 1.10)),
    (0.46, 0.26, 24, 0.58, (0.70, 0.80, 1.00), (1.10, 1.02)),
    (0.56, 0.40, 20, 0.66, (1.00, 0.72, 0.54), (1.02, 1.10)),
    (0.45, 0.34, 20, 0.59, (0.66, 0.76, 1.00), (1.10, 1.02)),
    (0.52, 0.30, 17, 0.62, (1.00, 0.66, 0.50), (1.02, 1.10)),
]

HAVE_RAQM = features.check("raqm")
if not HAVE_RAQM:
    import arabic_reshaper
    from bidi.algorithm import get_display

    _RESHAPER = arabic_reshaper.ArabicReshaper(
        configuration={
            "delete_harakat": False,
            "support_zwj": True,
            "use_unshaped_instead_of_isolated": True,
        }
    )

RTL_KW = {"direction": "rtl", "language": "fa"} if HAVE_RAQM else {}
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def shape(text: str) -> str:
    if HAVE_RAQM:
        return text
    return get_display(_RESHAPER.reshape(text))


def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    key = (str(path), size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(str(path), size)
    return _FONT_CACHE[key]


def smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def ease_out(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1.0 - (1.0 - x) ** 3


# ---- text layers ----------------------------------------------------------


def rtl_layer(text: str, size: int, fill: tuple[int, int, int] = WHITE,
              font_path: Path = FONT_BOLD) -> Image.Image:
    font = load_font(font_path, size)
    shaped = shape(text)
    left, top, right, bottom = font.getbbox(shaped, **RTL_KW)
    width, height = right - left, bottom - top
    layer = Image.new("RGBA", (width + 2 * PAD, height + 2 * PAD), (0, 0, 0, 0))
    shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).text(
        (PAD - left, PAD - top + 10), shaped, font=font, fill=(0, 0, 0, 220), **RTL_KW
    )
    layer = Image.alpha_composite(layer, shadow.filter(ImageFilter.GaussianBlur(12)))
    ImageDraw.Draw(layer).text(
        (PAD - left, PAD - top), shaped, font=font, fill=fill, **RTL_KW
    )
    return layer


def text_width(text: str, size: int, font_path: Path = FONT_BOLD) -> int:
    font = load_font(font_path, size)
    left, _top, right, _bottom = font.getbbox(shape(text), **RTL_KW)
    return right - left


def fit_size(lines: list[str], max_width: int, start: int = 104,
             minimum: int = 56, font_path: Path = FONT_BOLD) -> int:
    size = start
    while size > minimum and max(text_width(s, size, font_path) for s in lines) > max_width:
        size -= 2
    return size


def latin_layer(text: str, size: int, fill: tuple[int, int, int] = WHITE,
                tracking: int = 0, font_path: Path = FONT_BOLD) -> Image.Image:
    font = load_font(font_path, size)
    widths = [font.getlength(ch) for ch in text]
    total = int(sum(widths) + tracking * max(0, len(text) - 1))
    ascent, descent = font.getmetrics()
    layer = Image.new("RGBA", (total + 2 * PAD, ascent + descent + 2 * PAD), (0, 0, 0, 0))
    shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))

    def draw(target: ImageDraw.ImageDraw, dy: int, color: tuple[int, int, int, int]) -> None:
        x = PAD
        for ch, w in zip(text, widths):
            target.text((x, PAD + dy), ch, font=font, fill=color)
            x += w + tracking

    draw(ImageDraw.Draw(shadow), 10, (0, 0, 0, 220))
    layer = Image.alpha_composite(layer, shadow.filter(ImageFilter.GaussianBlur(12)))
    draw(ImageDraw.Draw(layer), 0, fill)
    return layer


def rule_layer(width: int = 140, height: int = 5,
               color: tuple[int, int, int] = GOLD) -> Image.Image:
    layer = Image.new("RGBA", (width + 2 * PAD, height + 2 * PAD), (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle(
        (PAD, PAD, PAD + width, PAD + height), radius=height // 2, fill=color + (255,)
    )
    return layer


# ---- backdrops ------------------------------------------------------------

POSTER = Image.open(POSTER_PATH).convert("RGB")


def cover(img: Image.Image, w: int, h: int, focus_x: float = 0.5,
          focus_y: float = 0.5) -> Image.Image:
    scale = max(w / img.width, h / img.height)
    nw, nh = int(math.ceil(img.width * scale)), int(math.ceil(img.height * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    left = int(round((nw - w) * focus_x))
    top = int(round((nh - h) * focus_y))
    return resized.crop((left, top, left + w, top + h))


def backdrop(focus_x: float, focus_y: float, blur: float, brightness: float,
             tint: tuple[float, float, float], w: int = BASE_W,
             h: int = BASE_H) -> Image.Image:
    img = cover(POSTER, w, h, focus_x, focus_y)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr *= brightness
    arr *= np.asarray(tint, dtype=np.float32)
    np.clip(arr, 0.0, 1.0, out=arr)
    return Image.fromarray((arr * 255.0).astype(np.uint8), "RGB")


def make_overlay(top_dark: float, bottom_dark: float, vignette: float) -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W / 2) / (W / 2)
    ny = (yy - H / 2) / (H / 2)
    radius = np.sqrt(nx * nx + ny * ny)
    alpha = np.clip((radius - 0.35) / 0.9, 0.0, 1.0) ** 1.7 * vignette
    ty = yy / H
    alpha = np.maximum(alpha, np.clip(1.0 - ty / 0.26, 0.0, 1.0) ** 1.5 * top_dark)
    alpha = np.maximum(alpha, np.clip((ty - 0.66) / 0.34, 0.0, 1.0) ** 1.4 * bottom_dark)
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    rgba[..., 3] = np.clip(alpha, 0.0, 1.0) * 255
    return Image.fromarray(rgba, "RGBA")


class Scene:
    def __init__(self, start: float, dur: float, bg: Image.Image,
                 overlay: Image.Image, items: list[dict], zoom: tuple[float, float],
                 pan: tuple[float, float] = (0.0, 0.0)):
        self.start, self.dur = start, dur
        self.bg, self.overlay, self.items = bg, overlay, items
        self.zoom, self.pan = zoom, pan

    def render(self, local_t: float) -> Image.Image:
        progress = min(1.0, max(0.0, local_t / self.dur))
        zoom = self.zoom[0] + (self.zoom[1] - self.zoom[0]) * progress
        cx = BASE_W / 2 + self.pan[0] * (progress - 0.5)
        cy = BASE_H / 2 + self.pan[1] * (progress - 0.5)
        bw, bh = BASE_W / zoom, BASE_H / zoom
        x0 = min(max(cx - bw / 2, 0.0), BASE_W - bw)
        y0 = min(max(cy - bh / 2, 0.0), BASE_H - bh)
        frame = self.bg.resize(
            (W, H), Image.Resampling.BILINEAR, box=(x0, y0, x0 + bw, y0 + bh)
        ).convert("RGBA")
        frame.paste(self.overlay, (0, 0), self.overlay)
        for item in self.items:
            appear = ease_out((local_t - item["appear"]) / 0.55)
            if appear <= 0.0:
                continue
            layer = item["layer"]
            x = (W - layer.width) // 2 + item.get("dx", 0)
            y = int(item["cy"] - layer.height / 2 + (1.0 - appear) * item.get("rise", 30))
            if appear < 0.999:
                alpha = ImageChops.multiply(
                    layer.getchannel("A"), Image.new("L", layer.size, int(255 * appear))
                )
                faded = layer.copy()
                faded.putalpha(alpha)
                frame.paste(faded, (x, y), faded)
            else:
                frame.paste(layer, (x, y), layer)
        return frame.convert("RGB")


def build_scenes() -> list[Scene]:
    overlay = make_overlay(0.5, 0.55, 0.6)
    scenes: list[Scene] = []

    # opening: the poster itself, Persian-subtitle credit in the dark bottom band
    opening_items = [
        {"layer": rule_layer(150, 5), "cy": 1452, "appear": 0.35},
        {"layer": rtl_layer("زیرنویس فارسی", 76), "cy": 1530, "appear": 0.5},
        {"layer": latin_layer("PERSIAN-SUBTITLE", 30, MUTED, tracking=6,
                              font_path=FONT_MEDIUM), "cy": 1622, "appear": 0.72, "rise": 18},
    ]
    scenes.append(Scene(
        0.0, OPEN_DUR,
        backdrop(0.5, 0.5, 0.0, 1.0, (1.0, 1.0, 1.0)),
        make_overlay(0.30, 0.85, 0.35),
        opening_items, (1.02, 1.10), pan=(0.0, -50.0),
    ))

    t = OPEN_DUR
    for i, (lines, look) in enumerate(zip(QUOTES, LOOKS)):
        fx, fy, blur, brightness, tint, zoom = look
        size = fit_size(lines, 900)
        line_h = int(size * 1.62)
        top = 880 - line_h * len(lines) // 2
        items: list[dict] = [{"layer": rule_layer(), "cy": top - 52, "appear": 0.2}]
        for j, line in enumerate(lines):
            items.append({
                "layer": rtl_layer(line, size),
                "cy": top + line_h * j + line_h // 2,
                "appear": 0.34 + 0.14 * j,
                "rise": 34,
            })
        direction = 1 if i % 2 == 0 else -1
        scenes.append(Scene(
            t, QUOTE_DUR,
            backdrop(fx, fy, blur, brightness, tint),
            overlay, items, zoom,
            pan=(36.0 * direction, -18.0 * direction),
        ))
        t += QUOTE_DUR

    end_items = [
        {"layer": latin_layer("AMISH AFFAIR", 78, WHITE, tracking=16), "cy": 830, "appear": 0.25},
        {"layer": rule_layer(150, 5), "cy": 920, "appear": 0.5},
        {"layer": rtl_layer("زیرنویس فارسی", 60), "cy": 1000, "appear": 0.68},
        {"layer": latin_layer("PERSIAN-SUBTITLE", 30, GOLD, tracking=6,
                              font_path=FONT_MEDIUM), "cy": 1092, "appear": 0.88, "rise": 18},
        {"layer": latin_layer("github.com/badifarmehdi-sketch/Persian-Subtitle", 26, MUTED,
                              tracking=1, font_path=FONT_MEDIUM), "cy": 1170,
         "appear": 1.05, "rise": 14},
    ]
    scenes.append(Scene(
        t, DURATION - t,
        backdrop(0.5, 0.45, 26, 0.5, (1.0, 0.68, 0.52)),
        make_overlay(0.45, 0.5, 0.7), end_items, (1.12, 1.02),
    ))
    return scenes


def frame_at(scenes: list[Scene], t: float) -> Image.Image:
    for idx in range(1, len(scenes)):
        boundary = scenes[idx].start
        if abs(t - boundary) <= TRANSITION / 2:
            blend = smoothstep((t - (boundary - TRANSITION / 2)) / TRANSITION)
            before = scenes[idx - 1]
            after = scenes[idx]
            left = before.render(min(t - before.start, before.dur - 1e-3))
            right = after.render(max(t - after.start, 0.0))
            return Image.blend(left, right, blend)
    scene = scenes[0]
    for candidate in scenes:
        if t >= candidate.start:
            scene = candidate
    return scene.render(min(t - scene.start, scene.dur - 1e-3))


# ---- soundtrack -----------------------------------------------------------

SR = 44100


def envelope(length: int, attack: float, release: float) -> np.ndarray:
    env = np.ones(length, dtype=np.float64)
    a = min(int(attack * SR), length)
    r = min(int(release * SR), length)
    if a > 1:
        env[:a] = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, a))
    if r > 1:
        env[-r:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, r))
    return env


def pad_voice(notes: list[float], dur: float, gain: float, phase: float) -> np.ndarray:
    length = int(dur * SR)
    tt = np.arange(length, dtype=np.float64) / SR
    sig = np.zeros(length, dtype=np.float64)
    for freq in notes:
        for detune, weight in ((0.9985, 0.55), (1.0015, 0.45)):
            ph = 2.0 * math.pi * freq * detune * tt
            sig += weight * (np.sin(ph) + 0.22 * np.sin(2.0 * ph) + 0.07 * np.sin(3.0 * ph))
    tremolo = 1.0 + 0.06 * np.sin(2.0 * math.pi * 0.08 * tt + phase)
    return sig * envelope(length, 2.0, 2.2) * tremolo * (gain / len(notes))


def band_noise(samples: np.ndarray, window: int) -> np.ndarray:
    smooth = np.convolve(samples, np.ones(window) / window, mode="same")
    return samples - smooth


def synth_soundtrack(path: Path) -> None:
    n = int(DURATION * SR)
    t = np.arange(n, dtype=np.float64) / SR
    mix = np.zeros((n, 2), dtype=np.float64)
    rng = np.random.default_rng(20261220)

    def place(sig: np.ndarray, start: float, pan: float) -> None:
        i0 = int(round(start * SR))
        if i0 >= n or start < 0:
            return
        i1 = min(n, i0 + len(sig))
        seg = sig[: i1 - i0]
        mix[i0:i1, 0] += seg * math.sqrt((1.0 - pan) / 2.0)
        mix[i0:i1, 1] += seg * math.sqrt((1.0 + pan) / 2.0)

    # slow pads: Dm(add9) - Bbmaj7 - Fmaj7 - C(add9) - Dm
    chords = [
        (0.0, 6.4, [146.83, 174.61, 220.00, 261.63, 329.63]),
        (5.0, 6.4, [116.54, 146.83, 174.61, 220.00]),
        (10.0, 6.4, [87.31, 174.61, 220.00, 261.63, 329.63]),
        (15.0, 6.4, [130.81, 196.00, 293.66, 329.63]),
        (19.5, 6.0, [73.42, 146.83, 174.61, 220.00, 293.66]),
    ]
    for idx, (start, dur, notes) in enumerate(chords):
        place(pad_voice(notes, dur, 0.45, phase=idx * 1.7), start,
              pan=(-0.22 if idx % 2 else 0.22))

    # sub bass under everything
    sub = np.sin(2.0 * math.pi * 73.42 * t) * (0.8 + 0.2 * np.sin(2.0 * math.pi * 0.09 * t))
    sub *= envelope(n, 1.5, 2.5) * 0.22
    mix[:, 0] += sub
    mix[:, 1] += sub

    # airy high noise, one independent channel each side
    for ch, skew in ((0, 0.9), (1, 1.0)):
        air = band_noise(rng.standard_normal(n), 90)
        air *= (0.65 + 0.35 * np.sin(2.0 * math.pi * (0.13 + 0.03 * ch) * t))
        air *= envelope(n, 1.5, 2.5) * 0.05 * skew
        mix[:, ch] += air

    # a soft thump and an airy swell on every cut
    boundaries = [OPEN_DUR + i * QUOTE_DUR for i in range(len(QUOTES) + 1)]
    for boundary in boundaries:
        length = int(1.1 * SR)
        tt = np.arange(length, dtype=np.float64) / SR
        thump = np.sin(2.0 * math.pi * 48.0 * tt) * np.exp(-tt * 6.5)
        thump *= np.clip(tt / 0.015, 0.0, 1.0) * 0.3
        place(thump, boundary - 0.02, 0.0)

        w0 = max(0.0, boundary - 0.5)
        w1 = min(DURATION, boundary + 0.16)
        if w1 <= w0:
            continue
        wl = int((w1 - w0) * SR)
        rel = np.arange(wl, dtype=np.float64) / SR + (w0 - boundary)
        amp = np.where(
            rel < 0.0,
            np.clip((rel + 0.5) / 0.5, 0.0, 1.0) ** 2.4,
            np.clip(1.0 - rel / 0.16, 0.0, 1.0) ** 1.6,
        )
        swell = band_noise(rng.standard_normal(wl), 36) * amp * 0.12
        place(swell, w0, 0.0)

    fade_in = int(1.0 * SR)
    fade_out = int(2.0 * SR)
    mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None]
    peak = float(np.max(np.abs(mix))) or 1.0
    mix *= 0.75 / peak
    mix = np.tanh(mix * 1.15) / 1.15
    peak = float(np.max(np.abs(mix))) or 1.0
    mix *= 0.9 / peak

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((mix * 32767.0).astype("<i2").tobytes())


# ---- output ---------------------------------------------------------------


def build_preview_sheet(previews: list[tuple[float, Image.Image]]) -> None:
    tw, th = 300, 533
    cols, rows = 3, 3
    sheet = Image.new("RGB", (cols * tw, rows * th), (10, 8, 9))
    draw = ImageDraw.Draw(sheet)
    font = load_font(FONT_MEDIUM, 22)
    for i, (t, img) in enumerate(previews[: cols * rows]):
        x = (i % cols) * tw
        y = (i // cols) * th
        sheet.paste(img.resize((tw, th), Image.Resampling.LANCZOS), (x, y))
        draw.rectangle((x + 8, y + 8, x + 86, y + 42), fill=(0, 0, 0))
        draw.text((x + 14, y + 12), f"{t:.1f}s", font=font, fill=(255, 235, 200))
    sheet.save(OUT_DIR / "preview-sheet.jpg", quality=88)


def encode(scenes: list[Scene], soundtrack: Path, out_path: Path) -> list[tuple[float, Image.Image]]:
    sample_times = [1.5, 4.0, 6.6, 9.3, 12.0, 14.7, 17.4, 20.1, 23.5]
    sample_frames = {int(round(s * FPS)): s for s in sample_times}
    previews: list[tuple[float, Image.Image]] = []
    fade_start = DURATION - 0.9

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(soundtrack),
        "-vf", (
            f"format=yuv420p,noise=alls=6:allf=t,"
            f"fade=t=in:st=0:d=0.6,fade=t=out:st={fade_start:.2f}:d=0.9"
        ),
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-c:a", "aac", "-b:a", "192k",
        "-t", f"{DURATION}",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(N_FRAMES):
        t = i / FPS
        img = frame_at(scenes, t)
        if i in sample_frames:
            previews.append((sample_frames[i], img.copy()))
        proc.stdin.write(img.tobytes())
        if i % 90 == 0:
            print(f"  frame {i}/{N_FRAMES}", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    return previews


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"text engine: {'raqm' if HAVE_RAQM else 'arabic-reshaper+bidi'}", flush=True)
    print("synthesizing soundtrack...", flush=True)
    soundtrack = OUT_DIR / "soundtrack.wav"
    synth_soundtrack(soundtrack)
    print("building scenes...", flush=True)
    scenes = build_scenes()
    print("rendering frames...", flush=True)
    out_video = OUT_DIR / VIDEO_NAME
    previews = encode(scenes, soundtrack, out_video)
    build_preview_sheet(previews)
    print(f"wrote {out_video} ({out_video.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
