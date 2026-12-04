"""
Turns a portrait photo into the ASCII-art profile card (light_mode.svg / dark_mode.svg)
used by today.py.

Usage:
    python make_ascii.py photo.png

Edit the PROFILE dict below with your own details, then run it.
Rendering is done by shape-matching: for every cell of the grid, the glyph whose
shape best matches that patch of the photo is chosen (much sharper than a plain
brightness ramp).
"""
import sys
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

# ----------------------------------------------------------------------------
# 1. YOUR DETAILS  (edit these)
# ----------------------------------------------------------------------------

PROFILE = {
    "handle": "Lakshith07",
    "os": "Windows 11, Android, Linux",
    "host": "Vishnu Institute of Technology",
    "kernel": "B.Tech CSE",
    "ide": "VS Code",

    "lang_prog": "Java, Python, JavaScript, C",
    "lang_comp": "HTML, CSS, SQL, JSON",
    "lang_real": "English, Telugu, Hindi",

    "hobby_soft": "Web Development, AI, Open Source",
    "hobby_hard": "Building Projects, Problem Solving",

    "email_personal": "bezawadalakshith05@gmail.com",
    "email_work": "24pa1a0532@vishnu.edu.in",

    "linkedin": "bezawada-lakshith",
    "discord": "bezawadalakshith_04818",
}

# ----------------------------------------------------------------------------
# 2. ASCII GRID SETTINGS
# ----------------------------------------------------------------------------
COLS, ROWS = 60, 46          # grid size
CELL_W, CELL_H = 6, 11       # px per char in the SVG (font-size 10px)
CROP_TOP, CROP_H, CROP_CX = 0.07, 0.74, 0.50   # crop: top, height, centre-x (fractions of photo)
FACE_GAMMA = 1.2   # >1 = darker mid-tones (more ink on skin)
SS = 4                       # supersampling used for glyph matching
GW, GH = CELL_W * SS, CELL_H * SS

CHARSET = [chr(c) for c in range(33, 127)]  # printable ASCII w/o space


def load_subject(path):
    """Crop around the head & shoulders, remove the blue studio background."""
    im = Image.open(path).convert("RGB")
    W, H = im.size
    aspect = (COLS * CELL_W) / (ROWS * CELL_H)           # target w/h
    top = int(H * CROP_TOP)
    ch = int(H * CROP_H)
    cw = int(ch * aspect)
    left = int(W * CROP_CX - cw / 2)
    left = max(0, min(W - cw, left))
    im = im.crop((left, top, left + cw, top + ch))
    im = im.resize((COLS * GW, ROWS * GH), Image.LANCZOS)
    rgb = np.asarray(im)

    # --- background mask: strongly blue pixels
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1] / 255, hsv[..., 2] / 255
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    bg = (h > 95) & (h < 135) & (s > 0.30) & (v > 0.20) & (b > r + 25)
    bg = cv2.morphologyEx(bg.astype(np.uint8), cv2.MORPH_OPEN,
                          np.ones((7, 7), np.uint8))
    # keep only the background component(s) touching the image border
    n, lab = cv2.connectedComponents(bg)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    border.discard(0)
    bgm = np.isin(lab, list(border)).astype(np.uint8)
    bgm = cv2.dilate(bgm, np.ones((5, 5), np.uint8))
    subject = 1 - bgm
    subject = cv2.GaussianBlur(subject.astype(np.float32), (0, 0), 3)
    return rgb, subject


def tone_map(rgb, subject):
    """Luminance with local contrast boost so facial features pop."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 8))
    L = clahe.apply(L).astype(np.float32) / 255
    # two-scale unsharp mask: fine detail (eyes, brows, beard) + broad detail (hair, jaw)
    L = np.clip(L + 0.9 * (L - gaussian_filter(L, 5)), 0, 1)
    L = np.clip(L + 1.3 * (L - gaussian_filter(L, 16)), 0, 1)
    # lift the very dark end a little so hair / suit keep texture instead of solid black
    L = L ** 0.8
    # stretch using the face area (centre/upper part of the crop) so skin gets real shading
    Hh, Ww = L.shape
    face = L[int(Hh * 0.18):int(Hh * 0.65), int(Ww * 0.22):int(Ww * 0.78)]
    lo, hi = np.percentile(face, [2, 97])
    L = np.clip((L - lo) / (hi - lo), 0, 1)
    return L ** FACE_GAMMA


def glyph_bank():
    """Render every candidate char into a (GH, GW) ink map (0..1)."""
    font_px = GW / 0.602                         # DejaVu Sans Mono advance = .602 em
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                              int(round(font_px)))
    bank = []
    for ch in CHARSET:
        img = Image.new("L", (GW, GH), 0)
        d = ImageDraw.Draw(img)
        asc, desc = font.getmetrics()
        d.text((0, (GH - (asc + desc)) // 2), ch, font=font, fill=255)
        bank.append(np.asarray(img, np.float32) / 255)
    bank = np.stack(bank)
    # drop glyphs that are blank
    keep = bank.reshape(len(bank), -1).sum(1) > 4
    return [c for c, k in zip(CHARSET, keep) if k], bank[keep]


def to_ascii(ink, subject, chars, bank):
    """ink: (H,W) 0..1 desired ink coverage. Returns list of row strings."""
    bank_f = bank.reshape(len(bank), -1)
    bank_b = np.stack([gaussian_filter(g, 1.6) for g in bank]).reshape(len(bank), -1)
    # weak preference for lighter glyphs on very faint cells (cleaner look)
    out = []
    for ry in range(ROWS):
        row = []
        for cx in range(COLS):
            ys, xs = ry * GH, cx * GW
            sub = subject[ys:ys + GH, xs:xs + GW].mean()
            if sub < 0.25:
                row.append(" ")
                continue
            t = ink[ys:ys + GH, xs:xs + GW]
            if t.mean() < 0.05:
                row.append(" ")
                continue
            tf = t.reshape(-1)
            tb = gaussian_filter(t, 1.6).reshape(-1)
            err = ((bank_f - tf) ** 2).sum(1) + 1.5 * ((bank_b - tb) ** 2).sum(1)
            row.append(chars[int(err.argmin())])
        out.append("".join(row))
    return out


# ----------------------------------------------------------------------------
# 3. SVG TEMPLATE  (same structure + element ids as the reference, so today.py works)
# ----------------------------------------------------------------------------
THEMES = {
    "light": dict(bg="#f6f8fa", fg="#24292f", key="#953800", value="#0a3069",
                  add="#1a7f37", dele="#cf222e", cc="#c2cfde"),
    "dark": dict(bg="#161b22", fg="#c9d1d9", key="#ffa657", value="#a5d6ff",
                 add="#3fb950", dele="#f85149", cc="#616e7f"),
}


LINE_W = 58   # characters per info line (16px font => ~9.6px/char => fits 985px card)


def build_svg(theme, rows):
    t, p = THEMES[theme], PROFILE
    art = "\n".join(
        f'<tspan x="15" y="{22 + i * CELL_H}">{escape(r.rstrip())}</tspan>'
        for i, r in enumerate(rows))

    def line(y, key, val, sub=None, total=None):
        k = f'<tspan class="key">{key}</tspan>'
        if sub:
            k += f'.<tspan class="key">{sub}</tspan>'
        keylen = len(key) + (len(sub) + 1 if sub else 0)
        n = max(2, LINE_W - 5 - keylen - len(val))        # dots so the value ends at the card edge
        return (f'<tspan x="390" y="{y}" class="cc">. </tspan>{k}:'
                f'<tspan class="cc"> {"." * n} </tspan>'
                f'<tspan class="value">{escape(val)}</tspan>')

    hdr = lambda y, title: (f'<tspan x="390" y="{y}">{title}</tspan> -' +
                            "—" * max(4, LINE_W - len(title) - 5) + "-—-")
    handle_hdr = (f'<tspan x="390" y="30">{escape(p["handle"])}</tspan> -' +
                  "—" * max(4, LINE_W - len(p["handle"]) - 5) + "-—-")

    right = [
        handle_hdr,
        line(50, "OS", p["os"], total=36),
        (f'<tspan x="390" y="70" class="cc">. </tspan><tspan class="key">Uptime</tspan>:'
         f'<tspan class="cc" id="age_data_dots"> ...................... </tspan>'
         f'<tspan class="value" id="age_data">0 years, 0 months, 0 days</tspan>'),
        line(90, "Host", p["host"], total=40),
        line(110, "Kernel", p["kernel"]),
        line(130, "IDE", p["ide"], total=36),
        '<tspan x="390" y="150" class="cc">. </tspan>',
        line(170, "Languages", p["lang_prog"], sub="Programming", total=44),
        line(190, "Languages", p["lang_comp"], sub="Computer", total=44),
        line(210, "Languages", p["lang_real"], sub="Real", total=44),
        '<tspan x="390" y="230" class="cc">. </tspan>',
        line(250, "Hobbies", p["hobby_soft"], sub="Software", total=40),
        line(270, "Hobbies", p["hobby_hard"], sub="Hardware", total=40),
        hdr(310, "- Contact"),
        line(330, "Email", p["email_personal"], sub="Personal", total=44),
        line(350, "Email", p["email_work"], sub="Work", total=44),
        line(370, "LinkedIn", p["linkedin"], total=44),
        line(390, "Discord", p["discord"], total=44),
        hdr(450, "- GitHub Stats"),
        ('<tspan x="390" y="470" class="cc">. </tspan><tspan class="key">Repos</tspan>:'
         '<tspan class="cc" id="repo_data_dots"> .... </tspan><tspan class="value" id="repo_data">0</tspan> '
         '{<tspan class="key">Contributed</tspan>: <tspan class="value" id="contrib_data">0</tspan>} | '
         '<tspan class="key">Stars</tspan>:<tspan class="cc" id="star_data_dots"> ........... </tspan>'
         '<tspan class="value" id="star_data">0</tspan>'),
        ('<tspan x="390" y="490" class="cc">. </tspan><tspan class="key">Commits</tspan>:'
         '<tspan class="cc" id="commit_data_dots"> ................. </tspan><tspan class="value" id="commit_data">0</tspan> | '
         '<tspan class="key">Followers</tspan>:<tspan class="cc" id="follower_data_dots"> ....... </tspan>'
         '<tspan class="value" id="follower_data">0</tspan>'),
        ('<tspan x="390" y="510" class="cc">. </tspan><tspan class="key">Lines of Code on GitHub</tspan>:'
         '<tspan class="cc" id="loc_data_dots">. </tspan><tspan class="value" id="loc_data">0</tspan> ( '
         '<tspan class="addColor" id="loc_add">0</tspan><tspan class="addColor">++</tspan>, '
         '<tspan id="loc_del_dots"> </tspan><tspan class="delColor" id="loc_del">0</tspan>'
         '<tspan class="delColor">--</tspan> )'),
    ]
    right_txt = "\n".join(right)

    return f"""<?xml version='1.0' encoding='UTF-8'?>
<svg xmlns="http://www.w3.org/2000/svg" font-family="ConsolasFallback,Consolas,monospace" width="985px" height="530px" font-size="16px">
<style>
@font-face {{
src: local('Consolas'), local('Consolas Bold');
font-family: 'ConsolasFallback';
font-display: swap;
-webkit-size-adjust: 109%;
size-adjust: 109%;
}}
.key {{fill: {t['key']};}}
.value {{fill: {t['value']};}}
.addColor {{fill: {t['add']};}}
.delColor {{fill: {t['dele']};}}
.cc {{fill: {t['cc']};}}
text, tspan {{white-space: pre;}}
</style>
<rect width="985px" height="530px" fill="{t['bg']}" rx="15"/>
<text x="15" y="22" fill="{t['fg']}" font-size="10px" class="ascii">
{art}
</text>
<text x="390" y="30" fill="{t['fg']}">
{right_txt}
</text>
</svg>
"""


def preview_png(rows, theme, path):
    """Quick PNG preview of the ASCII art (so you can check the face)."""
    t = THEMES[theme]
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 20)
    cw, chh = 12, 22
    img = Image.new("RGB", (COLS * cw + 20, ROWS * chh + 20), t["bg"])
    d = ImageDraw.Draw(img)
    for i, r in enumerate(rows):
        d.text((10, 10 + i * chh), r, font=font, fill=t["fg"])
    img.save(path)



if __name__ == "__main__":
    SVG_NS = "{http://www.w3.org/2000/svg}"

    for theme in ("light", "dark"):
        source_file = f"{theme}_mode.svg"

        # Read the existing ASCII portrait from the SVG
        tree = ET.parse(source_file)
        root = tree.getroot()

        ascii_element = root.find(
            f".//{SVG_NS}text[@class='ascii']"
        )

        if ascii_element is None:
            raise ValueError(
                f"ASCII portrait not found in {source_file}"
            )

        rows = [
            span.text or ""
            for span in ascii_element.findall(f"{SVG_NS}tspan")
        ]

        # Rebuild SVG with updated PROFILE details
        output = build_svg(theme, rows)

        with open(source_file, "w", encoding="utf-8") as f:
            f.write(output)

        print(f"Updated {source_file} successfully")
