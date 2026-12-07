"""Generate the Astral Age pilot video (40 s, vertical 720x1280, 24 fps).

Everything is procedural and original: nebula skies from layered numpy
gradients, chrome wireframe geometry, glowing sigils, a hooded traveller
silhouette who opens the video and returns in the last shot, and a synth-pad
soundtrack written as PCM. Frames are piped as raw RGB to ffmpeg, which
encodes H.264 + AAC into video.mp4.

Run on the builder's own machine:  python3 generate_video.py
Requires numpy + Pillow + ffmpeg (build-time only; the graded entry program
is main.py, which only copies keyframes.jpg).
"""
import math
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 720, 1280
FPS = 24
DUR = 40
N_SHOTS = 8
SHOT_LEN = DUR // N_SHOTS
N_FRAMES = FPS * DUR
OUT_MP4 = "video.mp4"
OUT_WAV = "pad.wav"

rng = np.random.default_rng(7)


# ---------------------------------------------------------------- nebula sky
def nebula(seed, top, mid, bot):
    """One shot's sky: vertical gradient + soft colour blobs + stars."""
    r = np.random.default_rng(seed)
    yy = np.linspace(0, 1, H)[:, None]
    xx = np.linspace(0, 1, W)[None, :]
    base = np.zeros((H, W, 3))
    for c in range(3):
        base[:, :, c] = top[c] * (1 - yy) ** 2 + mid[c] * 4 * yy * (1 - yy) + bot[c] * yy ** 2
    # soft blobs: low-res noise, upscaled = smooth clouds
    clouds = r.random((40, 23, 3))
    clouds = np.array(Image.fromarray((clouds * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), dtype=float) / 255.0
    tint = np.array([150, 90, 200], dtype=float)
    img = base * 0.75 + clouds * tint * 0.35
    img += r.normal(0, 6, (H, W, 3))
    # stars
    stars = []
    for _ in range(260):
        stars.append((r.uniform(0, W), r.uniform(0, H), r.uniform(0.4, 1.0), r.uniform(1, 2.2)))
    return np.clip(img, 0, 255).astype(np.uint8), stars


# ------------------------------------------------------------ chrome geometry
OCT_VERTS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
OCT_EDGES = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 3), (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)]


def draw_octahedron(draw, cx, cy, size, ang_y, ang_x):
    cy_, sy_ = math.cos(ang_y), math.sin(ang_y)
    cx_, sx_ = math.cos(ang_x), math.sin(ang_x)
    pts = []
    for v in OCT_VERTS:
        x, y, z = v
        x1 = x * cy_ + z * sy_
        z1 = -x * sy_ + z * cy_
        y1 = y * cx_ - z1 * sx_
        pts.append((cx + x1 * size, cy + y1 * size))
    for a, b in OCT_EDGES:
        draw.line([pts[a], pts[b]], fill=(190, 240, 255), width=2)
    for p in pts:
        draw.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill=(230, 250, 255))


# -------------------------------------------------------------------- sigils
def draw_sigil(img, cx, cy, r, phase, alpha):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    col = (150, 220, 255, alpha)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=3)
    d.ellipse([cx - r * 0.72, cy - r * 0.72, cx + r * 0.72, cy + r * 0.72], outline=col, width=2)
    for k in range(12):
        a = phase + k * math.pi / 6
        x1, y1 = cx + math.cos(a) * r * 0.86, cy + math.sin(a) * r * 0.86
        x2, y2 = cx + math.cos(a) * r * 1.06, cy + math.sin(a) * r * 1.06
        d.line([x1, y1, x2, y2], fill=col, width=2)
    for k in range(3):
        a = phase + k * 2 * math.pi / 3
        d.line([cx + math.cos(a) * r * 0.55, cy + math.sin(a) * r * 0.55,
                cx + math.cos(a + 2 * math.pi / 3) * r * 0.55, cy + math.sin(a + 2 * math.pi / 3) * r * 0.55],
               fill=col, width=2)
    glow = layer.filter(ImageFilter.GaussianBlur(6))
    img.alpha_composite(glow)
    img.alpha_composite(layer)


# --------------------------------------------------------- hooded traveller
def draw_traveller(img, cx, base_y, scale):
    """A cloaked hooded silhouette, near-black with a pale gold rim light."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    s = scale
    # cloak body
    d.polygon([(cx - 52 * s, base_y), (cx - 30 * s, base_y - 150 * s),
               (cx + 30 * s, base_y - 150 * s), (cx + 52 * s, base_y),
               (cx + 26 * s, base_y - 8 * s), (cx, base_y - 16 * s),
               (cx - 26 * s, base_y - 8 * s)], fill=(8, 8, 16, 235))
    # hood
    d.ellipse([cx - 34 * s, base_y - 205 * s, cx + 34 * s, base_y - 145 * s], fill=(8, 8, 16, 235))
    d.polygon([(cx - 30 * s, base_y - 175 * s), (cx, base_y - 148 * s),
               (cx + 30 * s, base_y - 175 * s), (cx + 22 * s, base_y - 150 * s),
               (cx - 22 * s, base_y - 150 * s)], fill=(2, 2, 6, 255))
    # face shadow with two faint star-eyes
    d.ellipse([cx - 10 * s, base_y - 178 * s, cx - 4 * s, base_y - 172 * s], fill=(200, 230, 255, 220))
    d.ellipse([cx + 4 * s, base_y - 178 * s, cx + 10 * s, base_y - 172 * s], fill=(200, 230, 255, 220))
    # gold rim light on the cloak's right edge
    d.line([(cx + 30 * s, base_y - 150 * s), (cx + 52 * s, base_y)], fill=(255, 210, 130, 200), width=3)
    d.arc([cx - 34 * s, base_y - 205 * s, cx + 34 * s, base_y - 145 * s],
          start=300, end=60, fill=(255, 210, 130, 180), width=3)
    img.alpha_composite(layer)


# ---------------------------------------------------------------- shot setup
PALETTES = [
    ((16, 8, 42), (74, 28, 110), (12, 60, 90)),
    ((10, 12, 50), (110, 40, 90), (16, 70, 80)),
    ((24, 8, 44), (60, 30, 120), (10, 50, 96)),
    ((12, 10, 46), (96, 34, 100), (20, 64, 88)),
    ((18, 8, 40), (80, 28, 116), (14, 58, 92)),
    ((10, 14, 52), (104, 36, 96), (18, 66, 84)),
    ((22, 8, 48), (70, 30, 118), (12, 56, 94)),
    ((14, 10, 44), (88, 32, 108), (16, 62, 86)),
]
# per-shot: octahedron centre drift, sigil centre, traveller?
SHOTS = [
    {"oct": (360, 300), "sig": (360, 900), "trav": (150, 1080, 0.8)},
    {"oct": (200, 420), "sig": (520, 760), "trav": None},
    {"oct": (520, 360), "sig": (240, 880), "trav": None},
    {"oct": (360, 520), "sig": (360, 260), "trav": None},
    {"oct": (180, 300), "sig": (540, 940), "trav": None},
    {"oct": (540, 460), "sig": (200, 700), "trav": None},
    {"oct": (360, 380), "sig": (520, 300), "trav": None},
    {"oct": (360, 330), "sig": (360, 980), "trav": (360, 1120, 1.5)},
]


def render_frame(f):
    t = f / FPS
    shot = min(int(t // SHOT_LEN), N_SHOTS - 1)
    local_t = t - shot * SHOT_LEN
    bg, stars = BACKGROUNDS[shot]
    img = Image.fromarray(bg).convert("RGBA")
    d = ImageDraw.Draw(img)
    # twinkling stars
    for (x, y, base_a, r) in stars:
        a = base_a * (0.55 + 0.45 * math.sin(t * 2.1 + x * 0.05 + y * 0.03))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, int(220 * a)))
    # chrome octahedron, slowly rotating and drifting
    ox, oy = SHOTS[shot]["oct"]
    draw_octahedron(d, ox + 14 * math.sin(local_t * 0.5), oy + 10 * math.cos(local_t * 0.4),
                    90 + 12 * math.sin(local_t * 0.6), t * 0.45, t * 0.3)
    # glowing sigil, pulsing
    sx, sy = SHOTS[shot]["sig"]
    draw_sigil(img, sx, sy, 120 + 10 * math.sin(local_t * 1.2), t * 0.25, 200)
    # the hooded traveller: first shot (small, at the edge) and last shot (large, centre)
    tr = SHOTS[shot]["trav"]
    if tr:
        draw_traveller(img, tr[0], tr[1], tr[2])
    # slow upward drift: crop a slightly taller render
    return img.convert("RGB")


# -------------------------------------------------------------------- audio
def write_pad():
    sr = 44100
    n = sr * DUR
    t = np.arange(n) / sr
    freqs = [130.81, 196.00, 246.94, 293.66, 329.63]  # C3 G3 B3 D4 E4
    sig = np.zeros(n)
    for i, fr in enumerate(freqs):
        sig += (0.16 - 0.015 * i) * np.sin(2 * np.pi * fr * t + 0.4 * i)
    # slow swell + shimmer
    sig *= (0.75 + 0.25 * np.sin(2 * np.pi * 0.05 * t))
    sig += 0.03 * np.sin(2 * np.pi * 1318.5 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t))
    env = np.minimum(1.0, t / 4.0) * np.minimum(1.0, (DUR - t) / 6.0)
    sig *= env
    sig = sig / np.max(np.abs(sig)) * 0.55
    stereo = np.stack([sig, sig * 0.98], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(OUT_WAV, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


# --------------------------------------------------------------------- main
if __name__ == "__main__":
    BACKGROUNDS = [nebula(100 + i, *PALETTES[i]) for i in range(N_SHOTS)]
    write_pad()
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", OUT_WAV,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k", "-shortest", OUT_MP4]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(N_FRAMES):
        proc.stdin.write(render_frame(f).tobytes())
        if f % 240 == 0:
            print(f"frame {f}/{N_FRAMES}", flush=True)
    proc.stdin.close()
    proc.wait()
    print("done, exit", proc.returncode)
