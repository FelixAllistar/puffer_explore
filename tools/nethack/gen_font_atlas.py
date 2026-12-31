#!/usr/bin/env python3
"""Bake anti-aliased DejaVuSansMono-Bold ASCII (32..126) glyph atlases into tools/nethack/nh_font_atlas.h."""
import os
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
OUT_PATH = "/home/felix/puffertank/puffer_nethack/tools/nethack/nh_font_atlas.h"

SPECS = [
    ("MAP", 18, 36, 26, 4),
    ("HUD", 13, 24, 18, 3),
    ("MSG", 11, 20, 15, 2),
    ("BIG", 22, 40, 32, 4),
]

def bake(name, cw, ch, pts, yoff):
    font = ImageFont.truetype(FONT_PATH, pts)
    rows = []
    for code in range(32, 127):
        ch_s = chr(code)
        img = Image.new("L", (cw, ch), 0)
        dr = ImageDraw.Draw(img)
        bbox = dr.textbbox((0, 0), ch_s, font=font)
        tw = bbox[2] - bbox[0]
        x = max(0, (cw - tw) // 2 - bbox[0])
        dr.text((x, yoff), ch_s, fill=255, font=font)
        rows.append(list(img.getdata()))
    return rows

with open(OUT_PATH, "w") as f:
    f.write("/* Auto-generated DejaVuSansMono-Bold alpha glyph atlases (ASCII 32..126) */\n")
    f.write("#pragma once\n#include <stdint.h>\n\n")
    for name, cw, ch, pts, yoff in SPECS:
        glyphs = bake(name, cw, ch, pts, yoff)
        f.write(f"#define NH_FONT_{name}_W {cw}\n")
        f.write(f"#define NH_FONT_{name}_H {ch}\n")
        f.write(f"static const uint8_t NH_FONT_{name}[95][{cw * ch}] = {{\n")
        for g in glyphs:
            f.write("  {" + ",".join(str(v) for v in g) + "},\n")
        f.write("};\n\n")
print("Wrote", OUT_PATH, "size =", os.path.getsize(OUT_PATH), "bytes")
