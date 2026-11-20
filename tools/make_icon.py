"""Draws the application icon (src/app/app.ico): an optimized-looking truss
bracket on a dark rounded tile. Run with the validation venv's Python (PIL):
    validation\\.venv\\Scripts\\python tools\\make_icon.py
"""
import math
import os
from PIL import Image, ImageDraw

S = 1024  # drawn large, downsampled for each icon size


def draw():
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pad = 40
    d.rounded_rectangle([pad, pad, S - pad, S - pad], radius=190, fill=(30, 34, 42, 255))

    # Members of a cantilever truss: support on the left, load at the right tip.
    nodes = {
        "a": (230, 250), "b": (230, 770), "c": (470, 330), "d": (470, 640),
        "e": (690, 420), "f": (690, 560), "g": (820, 495),
    }
    members = [("a", "c", 70), ("b", "d", 78), ("c", "e", 58), ("d", "f", 62), ("e", "g", 48),
               ("f", "g", 50), ("a", "d", 40), ("c", "d", 34), ("c", "f", 30), ("e", "f", 26)]

    def heat(t):  # blue -> green -> yellow -> red, like the stress view
        stops = [(0.0, (60, 110, 230)), (0.4, (60, 200, 140)), (0.7, (240, 210, 60)), (1.0, (235, 80, 60))]
        for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
            if t <= t1:
                u = (t - t0) / (t1 - t0)
                return tuple(int(c0[k] + u * (c1[k] - c0[k])) for k in range(3)) + (255,)
        return stops[-1][1] + (255,)

    for p, q, w in members:
        x0, y0 = nodes[p]; x1, y1 = nodes[q]
        t = min(1.0, (w - 24) / 56)
        d.line([x0, y0, x1, y1], fill=heat(t), width=w)
    for name, (x, y) in nodes.items():
        r = 44 if name in "ab" else 30
        d.ellipse([x - r, y - r, x + r, y + r], fill=(220, 225, 235, 255))
    # support hatch on the left, load arrow at the tip
    d.rectangle([150, 190, 182, 830], fill=(150, 160, 175, 255))
    gx, gy = nodes["g"]
    d.line([gx, gy + 40, gx, gy + 230], fill=(235, 80, 60, 255), width=26)
    d.polygon([(gx - 52, gy + 200), (gx + 52, gy + 200), (gx, gy + 290)], fill=(235, 80, 60, 255))
    return im


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "src", "app", "app.ico")
    im = draw()
    sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (24, 24), (16, 16)]
    im.save(out, format="ICO", sizes=sizes)
    im.resize((256, 256), Image.LANCZOS).save(os.path.join(here, "..", "src", "app", "app_icon.png"))
    print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    main()
