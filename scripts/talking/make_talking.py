#!/usr/bin/env python3
"""Build the 25-second vertical 'Black Knight' talking promo.

The character still is turned into a lip-synced clip with Wav2Lip (CPU) using
a Persian narration synthesized by Piper. Frames are then composited with
Pillow - talking panel, Persian captions, title card, haze and embers - and
encoded with a synthesized dark ambient soundtrack.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, features

try:  # optional, lets the user drop a .heic still
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
FONT_DIR = ROOT / "scripts" / "promo" / "fonts"
FONT_BOLD = FONT_DIR / "Vazirmatn-Bold.ttf"
FONT_MEDIUM = FONT_DIR / "Vazirmatn-Medium.ttf"

# ---- format -----------------------------------------------------------------
W, H = 1080, 1920
FPS = 25
TOTAL = 25.0
INTRO = 0.95
END_MIN = 2.1
GAP = 0.24
TALK_FPS = 25

PANEL_X, PANEL_Y = 36, 392
PANEL_W, PANEL_H = 1008, 567
CAPTION_TOP = 1030

WHITE = (245, 241, 234)
GOLD = (224, 172, 100)
MUTED = (188, 182, 174)
PAD = 44

SEGMENTS = [
    {
        "display": "سال ۲۰۷۱… زمین به جهنمی غیرقابل زندگی تبدیل شده!",
        "speech": "سال دو هزار و هفتاد و یک... زمین به جهنمی غیرقابل زندگی تبدیل شده!",
    },
    {
        "display": "هوای سمی، نفس کشیدن رو غیرممکن کرده و بقای انسان‌ها به راننده‌هایی مرموز به نام شوالیه‌ها وابسته‌ست.",
        "speech": "هوای سمی، نفس کشیدن رو غیرممکن کرده و بقای انسان ها به راننده هایی مرموز به نام شوالیه ها وابسته است.",
    },
    {
        "display": "اما وقتی یه پناهنده‌ی جوان با رؤیای تغییر دنیا وارد بازی می‌شه، رازهایی تاریک آشکار می‌شن…",
        "speech": "اما وقتی یه پناهنده ی جوان با رویای تغییر دنیا وارد بازی میشه، رازهایی تاریک آشکار میشن...",
    },
    {
        "display": "در دنیایی که نفس کشیدن یه امتیازه، برای زنده موندن باید جنگید!",
        "speech": "در دنیایی که نفس کشیدن یه امتیازه، برای زنده موندن باید جنگید!",
    },
    {
        "display": "Black Knight | شوالیه سیاه",
        "speech": "بلک نایت، شوالیه سیاه.",
    },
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


# ---- text layers ------------------------------------------------------------


def rtl_line(text: str, size: int, fill: tuple[int, int, int] = WHITE,
             font_path: Path = FONT_BOLD) -> Image.Image:
    font = load_font(font_path, size)
    shaped = shape(text)
    left, top, right, bottom = font.getbbox(shaped, **RTL_KW)
    w, h = right - left, bottom - top
    layer = Image.new("RGBA", (w + 2 * PAD, h + 2 * PAD), (0, 0, 0, 0))
    shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    x, y = PAD - left, PAD - top
    ImageDraw.Draw(shadow).text((x, y + 8), shaped, font=font, fill=(0, 0, 0, 225), **RTL_KW)
    layer = Image.alpha_composite(layer, shadow.filter(ImageFilter.GaussianBlur(10)))
    ImageDraw.Draw(layer).text((x, y), shaped, font=font, fill=fill + (255,), **RTL_KW)
    return layer


def latin_line(text: str, size: int, fill: tuple[int, int, int] = WHITE,
               tracking: int = 0, font_path: Path = FONT_BOLD) -> Image.Image:
    font = load_font(font_path, size)
    glyphs = [font.getlength(ch) for ch in text]
    total = int(sum(glyphs) + tracking * max(0, len(text) - 1))
    ascent, descent = font.getmetrics()
    bw, bh = total + 2 * PAD, ascent + descent + 2 * PAD
    layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))

    def draw(target: ImageDraw.ImageDraw, yoff: int, color: tuple[int, ...]) -> None:
        x = PAD
        for ch, gw in zip(text, glyphs):
            target.text((x, PAD + yoff), ch, font=font, fill=color)
            x += gw + tracking

    draw(ImageDraw.Draw(shadow), 8, (0, 0, 0, 225))
    layer = Image.alpha_composite(layer, shadow.filter(ImageFilter.GaussianBlur(10)))
    draw(ImageDraw.Draw(layer), 0, fill + (255,))
    return layer


def rule_layer(width: int = 150, height: int = 5,
               color: tuple[int, int, int] = GOLD) -> Image.Image:
    layer = Image.new("RGBA", (width + 2 * PAD, height + 2 * PAD), (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle(
        (PAD, PAD, PAD + width, PAD + height), radius=max(1, height // 2),
        fill=color + (255,),
    )
    return layer


def wrap_rtl(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        trial = (current + " " + word).strip()
        shaped = shape(trial)
        left, _top, right, _bottom = font.getbbox(shaped, **RTL_KW)
        if (right - left) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def caption_layer(text: str) -> Image.Image:
    size = 60
    lines: list[str] = []
    font = load_font(FONT_BOLD, size)
    for size in (60, 56, 52, 48, 44):
        font = load_font(FONT_BOLD, size)
        lines = wrap_rtl(text, font, 960)
        if len(lines) <= 3:
            break

    line_h = int(size * 1.58)
    bboxes = []
    for line in lines:
        shaped = shape(line)
        bboxes.append(font.getbbox(shaped, **RTL_KW))
    max_w = max(bb[2] - bb[0] for bb in bboxes)
    bw, bh = max_w + 2 * PAD, line_h * len(lines) + 2 * PAD
    layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d_main, d_sh = ImageDraw.Draw(layer), ImageDraw.Draw(shadow)
    for i, (line, bb) in enumerate(zip(lines, bboxes)):
        shaped = shape(line)
        x = (bw - (bb[2] - bb[0])) // 2 - bb[0]
        y = PAD + i * line_h + (line_h - (bb[3] - bb[1])) // 2 - bb[1]
        d_sh.text((x, y + 10), shaped, font=font, fill=(0, 0, 0, 235), **RTL_KW)
        d_main.text((x, y), shaped, font=font, fill=WHITE + (255,), **RTL_KW)
    return Image.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(12)), layer)


def paste_alpha(frame: Image.Image, layer: Image.Image, x: int, y: int,
                opacity: float = 1.0) -> None:
    if opacity <= 0.003:
        return
    if opacity >= 0.997:
        frame.paste(layer, (x, y), layer)
        return
    lut = [int(v * opacity) for v in range(256)]
    mask = layer.getchannel("A").point(lut)
    frame.paste(layer, (x, y), mask)


# ---- Piper narration --------------------------------------------------------


def trim_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    mask = np.abs(audio) > 0.006
    if not mask.any():
        return audio
    idx = np.flatnonzero(mask)
    a = max(0, idx[0] - int(0.03 * sr))
    b = min(len(audio), idx[-1] + int(0.05 * sr))
    out = audio[a:b].astype(np.float32).copy()
    fade = min(len(out), int(0.01 * sr))
    if fade > 1:
        out[:fade] *= np.linspace(0.0, 1.0, fade)
        out[-fade:] *= np.linspace(1.0, 0.0, fade)
    return out


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sr


def write_wav_mono(path: Path, audio: np.ndarray, sr: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def write_wav_stereo(path: Path, audio: np.ndarray, sr: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def synth_core_narration(voice_model: Path, workdir: Path) -> dict:
    """Synthesize every segment, fit the speech to the timeline, write files."""
    try:
        from piper_tts import PiperVoice, SynthesisConfig
    except ImportError:
        from piper import PiperVoice, SynthesisConfig

    voice = PiperVoice.load(str(voice_model))
    config = SynthesisConfig(
        length_scale=0.94, noise_scale=0.667, noise_w_scale=0.8,
        normalize_audio=True, volume=1.0, sentence_silence=0.0,
    )
    clips: list[np.ndarray] = []
    sr = 22050
    for i, segment in enumerate(SEGMENTS, 1):
        parts: list[np.ndarray] = []
        for chunk in voice.synthesize(segment["speech"], syn_config=config):
            sr = chunk.sample_rate
            parts.append(chunk.audio_float_array.astype(np.float32))
        if not parts:
            raise SystemExit(f"Piper returned no audio for segment {i}")
        gap = np.zeros(int(0.05 * sr), dtype=np.float32)
        joined = []
        for j, part in enumerate(parts):
            if j:
                joined.append(gap)
            joined.append(part)
        clip = trim_audio(np.concatenate(joined), sr)
        clips.append(clip)
        print(f"  segment {i}: {len(clip) / sr:.2f}s", flush=True)

    duration_raw = [len(c) / sr for c in clips]
    total_raw = sum(duration_raw) + GAP * (len(clips) - 1)
    budget = TOTAL - INTRO - END_MIN
    speed = max(1.0, total_raw / budget)
    print(f"  speech raw {total_raw:.2f}s, budget {budget:.2f}s, speed x{speed:.3f}", flush=True)

    raw_path = workdir / "core_raw.wav"
    core = np.zeros(int(round(total_raw * sr)), dtype=np.float32)
    pos = 0.0
    for clip in clips:
        a = int(round(pos * sr))
        core[a:a + len(clip)] += clip
        pos += len(clip) / sr + GAP
    write_wav_mono(raw_path, core, sr)

    core_path = workdir / "core.wav"
    if speed > 1.012:
        run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_path),
            "-filter:a", f"atempo={speed:.5f}", str(core_path),
        ])
    else:
        core_path = raw_path
    core, sr = read_wav_mono(core_path)
    core_dur = len(core) / sr
    spacing = GAP / speed if speed > 1.012 else GAP

    timings: list[tuple[float, float, str]] = []
    cursor = INTRO
    for i, (seg, dur) in enumerate(zip(SEGMENTS, duration_raw)):
        dur = dur / speed if speed > 1.012 else dur
        end = cursor + dur
        timings.append((cursor, end, seg["display"]))
        cursor = end + spacing
    if timings:
        last_start, _last_end, last_text = timings[-1]
        timings[-1] = (last_start, INTRO + core_dur, last_text)
    speech_end = INTRO + core_dur

    total_samples = int(round(TOTAL * sr))
    full = np.zeros(total_samples, dtype=np.float32)
    start = int(round(INTRO * sr))
    end = min(total_samples, start + len(core))
    full[start:end] = core[:end - start]
    narration_path = workdir / "narration.wav"
    write_wav_mono(narration_path, full, sr)

    narration44 = workdir / "narration44.wav"
    run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(narration_path),
        "-ar", "44100", "-ac", "1", str(narration44),
    ])
    print(f"  speech ends at {speech_end:.2f}s, end card {TOTAL - speech_end:.2f}s", flush=True)
    return {
        "core_path": core_path,
        "narration44": narration44,
        "timings": timings,
        "speech_end": speech_end,
        "core_dur": core_dur,
        "sr": sr,
    }


# ---- Wav2Lip ----------------------------------------------------------------


def detect_face_box(image_bgr: np.ndarray) -> list[int]:
    import cv2

    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
        path = Path(cv2.data.haarcascades) / name
        cascade = cv2.CascadeClassifier(str(path))
        if cascade.empty():
            continue
        faces = cascade.detectMultiScale(gray, 1.08, 5, minSize=(int(0.10 * w), int(0.10 * h)))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda r: int(r[2]) * int(r[3]))
            x1 = max(0, int(x - 0.10 * fw))
            x2 = min(w, int(x + 1.10 * fw))
            y1 = max(0, int(y - 0.18 * fh))
            y2 = min(h, int(y + 1.08 * fh))
            return [y1, y2, x1, x2]
    return [int(0.02 * h), int(0.80 * h), int(0.34 * w), int(0.66 * w)]


def prepare_image(src: Path, workdir: Path) -> tuple[Image.Image, Path, list[int]]:
    import cv2

    img = Image.open(src).convert("RGB")
    max_side = 1280
    scale = min(1.0, max_side / max(img.size))
    if scale < 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    still = workdir / "still.png"
    img.save(still)
    bgr = cv2.imread(str(still))
    if bgr is None:
        raise SystemExit(f"could not read image {src}")
    box = detect_face_box(bgr)
    print(f"  still {img.width}x{img.height}, face box (y1,y2,x1,x2)={box}", flush=True)
    return img, still, box


# Audio helpers for the mel spectrogram (same preprocessing as Wav2Lip).
AUDIO_SR = 16000
NUM_MELS = 80
N_FFT = 800
HOP_SIZE = 200
WIN_SIZE = 800
FMIN = 55
FMAX = 7600
PREEMPHASIS = 0.97
MIN_LEVEL_DB = -100
REF_LEVEL_DB = 20
MAX_ABS_VALUE = 4.0


def load_wav_for_mel(path: Path) -> np.ndarray:
    import librosa

    wav, _sr = librosa.load(str(path), sr=AUDIO_SR)
    return preemphasis(wav.astype(np.float64))


def preemphasis(wav: np.ndarray, k: float = PREEMPHASIS) -> np.ndarray:
    from scipy import signal

    return signal.lfilter([1.0, -k], [1.0], wav)


def mel_spectrogram(wav_path: Path) -> np.ndarray:
    import librosa

    wav = load_wav_for_mel(wav_path)
    stft = librosa.stft(y=wav, n_fft=N_FFT, hop_length=HOP_SIZE, win_length=WIN_SIZE)
    mel_basis = librosa.filters.mel(sr=AUDIO_SR, n_fft=N_FFT, n_mels=NUM_MELS, fmin=FMIN, fmax=FMAX)
    spec = np.dot(mel_basis, np.abs(stft))
    min_level = np.exp(MIN_LEVEL_DB / 20.0 * np.log(10.0))
    s_db = 20.0 * np.log10(np.maximum(min_level, spec)) - REF_LEVEL_DB
    return np.clip(
        (2.0 * MAX_ABS_VALUE) * ((s_db - MIN_LEVEL_DB) / (-MIN_LEVEL_DB)) - MAX_ABS_VALUE,
        -MAX_ABS_VALUE, MAX_ABS_VALUE,
    )


def split_mel_chunks(mel: np.ndarray, fps: float = 25.0, step: int = 16) -> list[np.ndarray]:
    chunks: list[np.ndarray] = []
    mel_length = mel.shape[1]
    multiplier = 80.0 / fps
    i = 0
    while True:
        start = int(i * multiplier)
        end = start + step
        if end > mel_length:
            chunks.append(mel[:, -step:])
            break
        chunks.append(mel[:, start:end])
        i += 1
    return chunks


def wav2lip_classes():
    import torch
    from torch import nn

    class Conv2d(nn.Module):
        def __init__(self, cin, cout, kernel_size, stride, padding, residual=False):
            super().__init__()
            self.conv_block = nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size, stride, padding),
                nn.BatchNorm2d(cout),
            )
            self.act = nn.ReLU(inplace=True)
            self.residual = residual

        def forward(self, x):
            out = self.conv_block(x)
            if self.residual:
                out = out + x
            return self.act(out)

    class Conv2dTranspose(nn.Module):
        def __init__(self, cin, cout, kernel_size, stride, padding, output_padding=0):
            super().__init__()
            self.conv_block = nn.Sequential(
                nn.ConvTranspose2d(cin, cout, kernel_size, stride, padding, output_padding),
                nn.BatchNorm2d(cout),
            )
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.act(self.conv_block(x))

    class Wav2Lip(nn.Module):
        def __init__(self):
            super().__init__()
            self.face_encoder_blocks = nn.ModuleList([
                nn.Sequential(Conv2d(6, 16, kernel_size=7, stride=1, padding=3)),
                nn.Sequential(
                    Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                    Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
                    Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
                ),
                nn.Sequential(
                    Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                    Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
                    Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
                    Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
                ),
                nn.Sequential(
                    Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                    Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
                    Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
                ),
                nn.Sequential(
                    Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
                    Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
                    Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
                ),
                nn.Sequential(
                    Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
                    Conv2d(512, 512, kernel_size=3, stride=1, padding=1, residual=True),
                ),
                nn.Sequential(
                    Conv2d(512, 512, kernel_size=3, stride=1, padding=0),
                    Conv2d(512, 512, kernel_size=1, stride=1, padding=0),
                ),
            ])
            self.audio_encoder = nn.Sequential(
                Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
                Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(32, 64, kernel_size=3, stride=(3, 1), padding=1),
                Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(64, 128, kernel_size=3, stride=3, padding=1),
                Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(128, 256, kernel_size=3, stride=(3, 2), padding=1),
                Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
                Conv2d(256, 512, kernel_size=3, stride=1, padding=0),
                Conv2d(512, 512, kernel_size=1, stride=1, padding=0),
            )
            self.face_decoder_blocks = nn.ModuleList([
                nn.Sequential(Conv2d(512, 512, kernel_size=1, stride=1, padding=0)),
                nn.Sequential(
                    Conv2dTranspose(1024, 512, kernel_size=3, stride=1, padding=0),
                    Conv2d(512, 512, kernel_size=3, stride=1, padding=1, residual=True),
                ),
                nn.Sequential(
                    Conv2dTranspose(1024, 512, kernel_size=3, stride=2, padding=1, output_padding=1),
                    Conv2d(512, 512, kernel_size=3, stride=1, padding=1, residual=True),
                    Conv2d(512, 512, kernel_size=3, stride=1, padding=1, residual=True),
                ),
                nn.Sequential(
                    Conv2dTranspose(768, 384, kernel_size=3, stride=2, padding=1, output_padding=1),
                    Conv2d(384, 384, kernel_size=3, stride=1, padding=1, residual=True),
                    Conv2d(384, 384, kernel_size=3, stride=1, padding=1, residual=True),
                ),
                nn.Sequential(
                    Conv2dTranspose(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
                    Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
                    Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
                ),
                nn.Sequential(
                    Conv2dTranspose(320, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
                    Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
                    Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
                ),
                nn.Sequential(
                    Conv2dTranspose(160, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
                    Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
                    Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
                ),
            ])
            self.output_block = nn.Sequential(
                Conv2d(80, 32, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(32, 3, kernel_size=1, stride=1, padding=0),
                nn.Sigmoid(),
            )

        def forward(self, audio_sequences, face_sequences):
            audio_embedding = self.audio_encoder(audio_sequences)
            feats = []
            x = face_sequences
            for block in self.face_encoder_blocks:
                x = block(x)
                feats.append(x)
            feats.reverse()
            x = audio_embedding
            for i, block in enumerate(self.face_decoder_blocks):
                x = block(x)
                x = torch.cat((x, feats[i]), dim=1)
            return self.output_block(x)

    return Wav2Lip


def run_wav2lip(still: Path, core_wav: Path, checkpoint: Path,
                box: list[int], workdir: Path) -> tuple[Path, int, int]:
    import cv2
    import torch

    torch.set_num_threads(min(8, max(1, (Path("/proc/cpuinfo").read_text().count("processor") if Path("/proc/cpuinfo").exists() else 4))))
    Wav2Lip = wav2lip_classes()
    model = Wav2Lip()
    try:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except Exception:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state.items()
    }
    model.load_state_dict(state)
    model.eval()
    model.to("cpu")

    image = cv2.imread(str(still))
    if image is None:
        raise SystemExit("could not read still image")
    h, w = image.shape[:2]
    y1, y2, x1, x2 = box
    y1, y2 = max(0, y1), min(h, y2)
    x1, x2 = max(0, x1), min(w, x2)
    face = cv2.resize(image[y1:y2, x1:x2], (96, 96))
    masked = face.copy()
    masked[48:] = 0
    face_input = np.concatenate((masked, face), axis=2).astype(np.float32) / 255.0

    mel = mel_spectrogram(core_wav)
    chunks = split_mel_chunks(mel, TALK_FPS)
    print(f"  mel chunks {len(chunks)} ({len(chunks) / TALK_FPS:.2f}s)", flush=True)

    talk_path = workdir / "talk.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
            "-r", str(TALK_FPS), "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "15",
            "-pix_fmt", "yuv420p", str(talk_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    batch_size = 32
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        n = len(batch)
        img_batch = np.repeat(face_input[None, ...], n, axis=0)
        mel_batch = np.asarray(batch, dtype=np.float32)[..., np.newaxis]
        img_t = torch.from_numpy(np.transpose(img_batch, (0, 3, 1, 2))).float()
        mel_t = torch.from_numpy(np.transpose(mel_batch, (0, 3, 1, 2))).float()
        with torch.no_grad():
            pred = model(mel_t, img_t)
        pred_np = pred.numpy().transpose(0, 2, 3, 1)
        pred_np = np.clip(pred_np * 255.0, 0, 255).astype(np.uint8)
        for predicted in pred_np:
            frame = image.copy()
            frame[y1:y2, x1:x2] = cv2.resize(predicted, (x2 - x1, y2 - y1))
            proc.stdin.write(frame.tobytes())
        print(f"  lip-sync batch {start + n}/{len(chunks)}", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed while encoding lip-sync frames")
    return talk_path, w, h


# ---- soundtrack -------------------------------------------------------------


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
    return sig * envelope(length, 2.2, 2.4) * tremolo * (gain / (max(1, len(notes)) * 2.0))


def band_noise(samples: np.ndarray, window: int) -> np.ndarray:
    smooth = np.convolve(samples, np.ones(window) / window, mode="same")
    return samples - smooth


def synth_mix(narration44: Path, speech_end: float, out_path: Path) -> None:
    n = int(round(TOTAL * SR))
    t = np.arange(n, dtype=np.float64) / SR
    mix = np.zeros((n, 2), dtype=np.float64)
    rng = np.random.default_rng(2071)

    def place(sig: np.ndarray, start: float, pan: float) -> None:
        i0 = int(round(start * SR))
        if i0 >= n or start < 0:
            return
        i1 = min(n, i0 + len(sig))
        seg = sig[: i1 - i0]
        mix[i0:i1, 0] += seg * math.sqrt((1.0 - pan) / 2.0)
        mix[i0:i1, 1] += seg * math.sqrt((1.0 + pan) / 2.0)

    chords = [
        (0.0, 7.2, [73.42, 110.0, 146.83, 174.61, 220.0]),
        (6.2, 7.2, [58.27, 116.54, 146.83, 174.61]),
        (12.4, 7.2, [49.0, 98.0, 146.83, 196.0]),
        (18.6, 7.2, [55.0, 110.0, 164.81, 220.0]),
    ]
    for idx, (start, dur, notes) in enumerate(chords):
        place(pad_voice(notes, dur, 0.42, phase=idx * 1.7), start,
              pan=(-0.22 if idx % 2 else 0.22))

    sub = (
        np.sin(2.0 * math.pi * 36.71 * t) * 0.55
        + 0.45 * np.sin(2.0 * math.pi * 73.42 * t + 0.2 * np.sin(2.0 * math.pi * 0.05 * t))
    )
    sub *= (0.8 + 0.2 * np.sin(2.0 * math.pi * 0.09 * t)) * envelope(n, 1.8, 2.5) * 0.18
    mix[:, 0] += sub
    mix[:, 1] += sub

    for ch, skew in ((0, 0.9), (1, 1.0)):
        air = band_noise(rng.standard_normal(n), 100)
        air *= (0.65 + 0.35 * np.sin(2.0 * math.pi * (0.13 + 0.03 * ch) * t))
        air *= envelope(n, 1.6, 2.5) * 0.035 * skew
        mix[:, ch] += air

    pulse = 0.4
    while pulse < speech_end:
        length = int(0.5 * SR)
        tt = np.arange(length, dtype=np.float64) / SR
        thump = np.sin(2.0 * math.pi * 55.0 * tt) * np.exp(-tt * 9.0)
        thump *= np.clip(tt / 0.02, 0.0, 1.0) * 0.16
        place(thump, pulse, 0.0)
        pulse += 1.15

    for at, gain in ((0.25, 0.30), (INTRO - 0.12, 0.20), (speech_end + 0.08, 0.42)):
        length = int(2.4 * SR)
        tt = np.arange(length, dtype=np.float64) / SR
        boom = np.sin(2.0 * math.pi * (48.0 * np.exp(-tt * 1.2) + 26.0) * tt)
        boom *= np.exp(-tt * 2.0) * np.clip(tt / 0.015, 0.0, 1.0) * gain
        place(boom, at, 0.0)

    r0, r1 = max(0.0, speech_end - 1.8), speech_end + 0.05
    wl = int((r1 - r0) * SR)
    if wl > 200:
        riser = band_noise(rng.standard_normal(wl), 24) * (np.linspace(0.0, 1.0, wl) ** 2.2) * 0.12
        place(riser, r0, 0.0)

    voice, vsr = read_wav_mono(narration44)
    if vsr != SR:
        raise SystemExit(f"unexpected narration rate {vsr}")
    if len(voice) < n:
        voice = np.pad(voice, (0, n - len(voice)))
    voice = voice[:n]
    peak = float(np.max(np.abs(voice))) or 1.0
    voice = voice / peak * 0.92

    block = 441
    blocks = len(voice) // block
    env = np.abs(voice[: blocks * block]).reshape(blocks, block).max(axis=1)
    env = np.convolve(env, np.ones(5) / 5.0, mode="same") if len(env) > 5 else env
    env_full = np.interp(t, np.linspace(0.0, TOTAL, len(env)), env)
    duck = 1.0 - 0.55 * np.clip(env_full / 0.12, 0.0, 1.0)
    mix *= duck[:, None]
    mix[:, 0] += voice
    mix[:, 1] += voice

    fade_in, fade_out = int(0.8 * SR), int(1.6 * SR)
    mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None]
    peak = float(np.max(np.abs(mix))) or 1.0
    mix *= 0.8 / peak
    mix = np.tanh(mix * 1.15) / 1.15
    peak = float(np.max(np.abs(mix))) or 1.0
    mix *= 0.92 / peak
    write_wav_stereo(out_path, mix, SR)


# ---- compositing -------------------------------------------------------------


def cover_crop(img: Image.Image, w: int, h: int, fx: float = 0.5, fy: float = 0.5) -> Image.Image:
    scale = max(w / img.width, h / img.height)
    nw, nh = int(math.ceil(img.width * scale)), int(math.ceil(img.height * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    left = int(round((nw - w) * min(1.0, max(0.0, fx))))
    top = int(round((nh - h) * min(1.0, max(0.0, fy))))
    return resized.crop((left, top, left + w, top + h))


def rounded_mask(w: int, h: int, radius: int) -> Image.Image:
    s = 4
    mask = Image.new("L", (w * s, h * s), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, w * s - 1, h * s - 1), radius=radius * s, fill=255
    )
    return mask.resize((w, h), Image.Resampling.LANCZOS)


def make_backdrop(image: Image.Image, fx: float, fy: float) -> Image.Image:
    bg = cover_crop(image, W, H, fx, fy)
    bg = bg.filter(ImageFilter.GaussianBlur(34))
    arr = np.asarray(bg, dtype=np.float32) / 255.0
    arr *= 0.44
    arr *= np.asarray([0.68, 0.86, 1.08], dtype=np.float32)
    np.clip(arr, 0.0, 1.0, out=arr)
    small = Image.fromarray((arr * 255.0).astype(np.uint8), "RGB")
    return small.resize((int(W * 1.10), int(H * 1.10)), Image.Resampling.BILINEAR)


def make_overlay() -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W / 2) / (W / 2)
    ny = (yy - H / 2) / (H / 2)
    radius = np.sqrt(nx * nx + ny * ny)
    alpha = np.clip((radius - 0.36) / 0.9, 0.0, 1.0) ** 1.7 * 0.58
    ty = yy / H
    alpha = np.maximum(alpha, np.clip(1.0 - ty / 0.20, 0.0, 1.0) ** 1.5 * 0.46)
    alpha = np.maximum(alpha, np.clip((ty - 0.66) / 0.34, 0.0, 1.0) ** 1.4 * 0.72)
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    rgba[..., 3] = (np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


class TalkReader:
    def __init__(self, path: Path, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.size = w * h * 3
        self.pos = -1
        self.last: Image.Image | None = None
        self.proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-i", str(path),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE,
        )

    def _read(self) -> Image.Image | None:
        assert self.proc.stdout is not None
        buf = self.proc.stdout.read(self.size)
        if len(buf) < self.size:
            return None
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(self.h, self.w, 3)
        return Image.fromarray(arr, "RGB")

    def frame_at(self, index: int) -> Image.Image:
        if index < 0:
            index = 0
        while self.pos < index:
            img = self._read()
            if img is None:
                break
            self.last = img
            self.pos += 1
        if self.last is None:
            self.last = Image.new("RGB", (self.w, self.h), (0, 0, 0))
        return self.last

    def close(self) -> None:
        if self.proc.stdout:
            self.proc.stdout.close()
        self.proc.wait()


def build_layers(image: Image.Image, face_box: list[int], timings: list[tuple[float, float, str]]):
    h, w = image.height, image.width
    y1, y2, x1, x2 = face_box
    fx = (x1 + x2) / 2.0 / w
    fy = (y1 + y2) / 2.0 / h
    bg_big = make_backdrop(image, fx, fy)
    overlay = make_overlay()

    year = rtl_line("سال ۲۰۷۱", 30, GOLD)
    title = latin_line("BLACK KNIGHT", 58, WHITE, tracking=14)
    title_fa = rtl_line("شوالیه سیاه", 44, GOLD)
    rule = rule_layer(150, 5)
    cap_rule = rule_layer(96, 4)

    end_title = latin_line("BLACK KNIGHT", 94, WHITE, tracking=18)
    end_rule = rule_layer(190, 5)
    end_fa = rtl_line("شوالیه سیاه", 62, GOLD)
    end_year = rtl_line("سال ۲۰۷۱", 30, MUTED)

    brand = latin_line("Persian-Subtitle  •  github.com/badifarmehdi-sketch/Persian-Subtitle",
                       20, MUTED, tracking=1, font_path=FONT_MEDIUM)

    captions = []
    for index, (start, end, text) in enumerate(timings):
        layer = caption_layer(text)
        if index == 0:
            show_start = max(0.0, start - 0.10)
        else:
            show_start = (timings[index - 1][1] + start) / 2.0
        if index == len(timings) - 1:
            show_end = end + 0.22
        else:
            show_end = (end + timings[index + 1][0]) / 2.0
        captions.append((layer, show_start, show_end))

    panel_mask = rounded_mask(PANEL_W, PANEL_H, 30)
    border = Image.new("RGBA", (PANEL_W, PANEL_H), (0, 0, 0, 0))
    ImageDraw.Draw(border).rounded_rectangle(
        (1, 1, PANEL_W - 2, PANEL_H - 2), radius=30, outline=GOLD + (175,), width=3
    )
    focus = (fx, fy)
    return {
        "bg_big": bg_big, "overlay": overlay, "focus": focus,
        "year": year, "title": title, "title_fa": title_fa, "rule": rule,
        "cap_rule": cap_rule, "captions": captions, "panel_mask": panel_mask,
        "border": border, "end_title": end_title, "end_rule": end_rule,
        "end_fa": end_fa, "end_year": end_year, "brand": brand,
    }


def compose(talk_path: Path, talk_w: int, talk_h: int, image: Image.Image,
            face_box: list[int], timings: list[tuple[float, float, str]],
            speech_end: float, core_dur: float, mix_wav: Path, out_video: Path,
            preview_path: Path) -> None:
    layers = build_layers(image, face_box, timings)
    reader = TalkReader(talk_path, talk_w, talk_h)
    veil = Image.new("RGB", (W, H), (5, 8, 12))
    black = Image.new("RGB", (W, H), (0, 0, 0))
    rng = np.random.default_rng(2071)
    dust = [
        {
            "x": rng.uniform(0.0, 1.0), "y": rng.uniform(0.0, 1.0),
            "s": rng.uniform(0.008, 0.028), "r": rng.uniform(0.8, 2.6),
            "a": rng.uniform(22, 80), "ph": rng.uniform(0.0, 6.28),
            "warm": rng.uniform(0.0, 1.0),
        }
        for _ in range(64)
    ]

    preview_times = [1.4, 4.2, 7.0, 9.8, 12.6, 15.4, 18.2, 21.0, 23.8]
    preview_frames = {int(round(t * FPS)): t for t in preview_times}
    previews: list[tuple[float, Image.Image]] = []
    total_frames = int(round(TOTAL * FPS))

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-i", str(mix_wav),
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

        zoom = 1.0 + 0.06 * (t / TOTAL)
        bg = layers["bg_big"]
        bw, bh = int(bg.width / zoom), int(bg.height / zoom)
        cx = bg.width / 2 + math.sin(t * 0.14) * 10
        cy = bg.height / 2 + math.cos(t * 0.11) * 12
        x0 = min(max(cx - bw / 2, 0.0), bg.width - bw)
        y0 = min(max(cy - bh / 2, 0.0), bg.height - bh)
        frame = bg.resize((W, H), Image.Resampling.BILINEAR, box=(x0, y0, x0 + bw, y0 + bh))
        frame.paste(layers["overlay"], (0, 0), layers["overlay"])

        # drifting embers and dust
        dust_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(dust_layer)
        for p in dust:
            py = (p["y"] - p["s"] * t) % 1.0
            px = p["x"] + 0.012 * math.sin(2.0 * math.pi * 0.11 * t + p["ph"])
            x, y, r = int(px * W), int(py * H), p["r"]
            if p["warm"] > 0.72:
                color = (236, 150, 84, int(p["a"]))
            else:
                color = (160, 214, 236, int(p["a"] * 0.8))
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        frame.paste(dust_layer, (0, 0), dust_layer)

        # talking panel
        local = t - INTRO
        if local <= 0.0:
            talk_index = 0
        elif local >= core_dur:
            talk_index = int(round(core_dur * TALK_FPS))
        else:
            talk_index = int(local * TALK_FPS)
        talk = reader.frame_at(talk_index)
        panel = cover_crop(talk, PANEL_W, PANEL_H, layers["focus"][0], layers["focus"][1])
        frame.paste(panel, (PANEL_X, PANEL_Y), layers["panel_mask"])
        frame.paste(layers["border"], (PANEL_X, PANEL_Y), layers["border"])

        # title block
        title_alpha = smoothstep((t - 0.25) / 0.7)
        if title_alpha > 0.0:
            for key, cy in (("year", 104), ("title", 182), ("title_fa", 256), ("rule", 316)):
                layer = layers[key]
                y = cy - layer.height // 2 - int((1.0 - title_alpha) * 14)
                paste_alpha(frame, layer, (W - layer.width) // 2, y, title_alpha)

        # captions
        cap_rule = layers["cap_rule"]
        for layer, show_start, show_end in layers["captions"]:
            if show_start <= t <= show_end:
                fade = min(
                    ease_out((t - show_start) / 0.14),
                    ease_out((show_end - t) / 0.14),
                )
                paste_alpha(frame, cap_rule, (W - cap_rule.width) // 2, 986, fade)
                paste_alpha(
                    frame, layer, (W - layer.width) // 2,
                    CAPTION_TOP - PAD + int((1.0 - fade) * 10), fade,
                )
                break

        # end card
        end_alpha = smoothstep((t - (speech_end + 0.10)) / 0.45)
        if end_alpha > 0.0:
            frame = Image.blend(frame, veil, 0.76 * end_alpha)
            for key, cy in (("end_title", 770), ("end_rule", 874), ("end_fa", 950), ("end_year", 1030)):
                layer = layers[key]
                y = cy - layer.height // 2 + int((1.0 - end_alpha) * 24)
                paste_alpha(frame, layer, (W - layer.width) // 2, y, end_alpha)

        brand = layers["brand"]
        paste_alpha(frame, brand, (W - brand.width) // 2, 1852 - brand.height // 2, 0.85)

        if t < 0.5:
            frame = Image.blend(black, frame, smoothstep(t / 0.5))

        rgb = frame.convert("RGB")
        if index in preview_frames:
            previews.append((preview_frames[index], rgb.copy()))
        proc.stdin.write(rgb.tobytes())
        if index % 100 == 0:
            print(f"  frame {index}/{total_frames}", flush=True)

    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed while encoding the final video")
    reader.close()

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--voice-model", required=True)
    parser.add_argument("--wav2lip", required=True)
    parser.add_argument("--out-dir", default=str(ROOT / "out" / "talking"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    workdir = out_dir / "work"
    workdir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "black-knight-talking-25s.mp4"
    preview_path = out_dir / "preview-sheet.jpg"

    print(f"text engine: {'raqm' if HAVE_RAQM else 'arabic-reshaper+bidi'}", flush=True)
    print("preparing still...", flush=True)
    image, still_path, face_box = prepare_image(Path(args.image), workdir)
    print("synthesizing narration...", flush=True)
    narration = synth_core_narration(Path(args.voice_model), workdir)
    print("generating lip-sync frames (CPU)...", flush=True)
    talk_path, talk_w, talk_h = run_wav2lip(
        still_path, narration["core_path"], Path(args.wav2lip), face_box, workdir
    )
    print("synthesizing soundtrack...", flush=True)
    mix_path = workdir / "mix.wav"
    synth_mix(narration["narration44"], narration["speech_end"], mix_path)
    print("compositing final video...", flush=True)
    compose(
        talk_path, talk_w, talk_h, image, face_box, narration["timings"],
        narration["speech_end"], narration["core_dur"], mix_path, out_video, preview_path,
    )
    print(f"wrote {out_video} ({out_video.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
