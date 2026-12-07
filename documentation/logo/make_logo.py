"""Draw the JAXVacua logo (wordmark and icon) in the StringJAX family style.

The emblem keeps the current logo's torus, drawn as a wireframe with depth: meridians in the blue-to-purple gradient,
parallels in orange, the outer equator in slate, and every line fading and thinning towards the back. The wordmark is
"JAX" in the gradient and "Vacua" in slate, over the motto, as in the current logo. Text is drawn as glyph outlines
(Roboto, Apache License 2.0), so the files need no font to display.

Writes, next to the documentation sources (the earlier logo, source/_static/jaxvacua_release_v2.png, is kept):
    source/_static/jaxvacua_logo.png   the wordmark with the emblem (transparent background)
    source/_static/jaxvacua_logo.svg   the same as vector graphics
    source/_static/jaxvacua_icon.png   the emblem alone, square (favicon)

Usage: python make_logo.py [FONT_DIR]   (FONT_DIR holds Roboto-Bold.ttf and Roboto-Regular.ttf; default /Library/Fonts)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

FONTS = Path(sys.argv[1] if len(sys.argv) > 1 else "/Library/Fonts")
BOLD = FontProperties(fname=str(FONTS / "Roboto-Bold.ttf"))
REGULAR = FontProperties(fname=str(FONTS / "Roboto-Regular.ttf"))
OUT = Path(__file__).resolve().parent.parent / "source" / "_static"

SLATE, MIST = "#3d4a5c", "#8b95a7"
BLUE, PURPLE, PINK, ORANGE = "#2f66f2", "#8b3cf0", "#e9a6d8", "#f08a3c"
matplotlib.rcParams["svg.fonttype"] = "path"


def rgb(c):
    return np.array(matplotlib.colors.to_rgb(c))


def mix(c1, c2, t):
    return tuple((1 - t) * rgb(c1) + t * rgb(c2))


def torus_curve(u, v, R, r, elev):
    """Screen coordinates and depth (1 at the front, 0 at the back) of torus points, seen from elevation elev."""
    x = (R + r * np.cos(v)) * np.cos(u)
    y = (R + r * np.cos(v)) * np.sin(u)
    z = r * np.sin(v)
    ys = y * np.cos(elev) - z * np.sin(elev)  # towards the viewer is negative
    zs = y * np.sin(elev) + z * np.cos(elev)
    depth = 0.5 * (1.0 - ys / (R + r))
    return x, zs, depth


def draw(ax, X, Y, depth, color, lw, cx, cy, s, a0=0.18, w0=0.35):
    pts = np.column_stack([cx + s * X, cy + s * Y])
    seg = np.stack([pts[:-1], pts[1:]], axis=1)
    d = 0.5 * (depth[:-1] + depth[1:])
    col = np.zeros((len(d), 4))
    col[:, :3] = rgb(color)
    col[:, 3] = a0 + (1 - a0) * d**1.5
    ax.add_collection(
        LineCollection(
            seg, colors=col, linewidths=lw * (w0 + (1 - w0) * d), capstyle="round"
        )
    )


def emblem(ax, cx, cy, size):
    R, r, elev = 1.0, 0.42, np.deg2rad(24.0)
    s = 0.5 * size / (R + r)
    t = np.linspace(0.0, 2.0 * np.pi, 720)
    for k in range(5):  # parallels
        v = np.pi * (k / 5.0 - 0.5) * 1.6
        X, Y, d = torus_curve(t, np.full_like(t, v), R, r, elev)
        draw(ax, X, Y, d, ORANGE, 1.1, cx, cy, s)
    n_mer = 18
    for k in range(n_mer):  # meridians
        u = 2.0 * np.pi * k / n_mer
        X, Y, d = torus_curve(np.full_like(t, u), t, R, r, elev)
        draw(
            ax, X, Y, d, mix(BLUE, PURPLE, 0.5 + 0.5 * np.cos(u - 0.6)), 1.15, cx, cy, s
        )
    X, Y, d = torus_curve(t, np.zeros_like(t), R, r, elev)  # the outer equator
    draw(ax, X, Y, d, SLATE, 2.8, cx, cy, s, a0=0.35, w0=0.55)


def word(ax, text, x, y, size, prop, color=None, gradient=None, spacing=0.0):
    """Draw text as outlines at (x, y), baseline left, of height size in data units; return the right edge."""
    if spacing:
        cursor = x
        for ch in text:
            cursor = (
                word(ax, ch, cursor, y, size, prop, color=color) + spacing
                if ch != " "
                else cursor + 0.32 * size
            )
        return cursor - spacing
    path = (
        Affine2D()
        .scale(size)
        .translate(x, y)
        .transform_path(TextPath((0, 0), text, size=1.0, prop=prop))
    )
    if gradient is None:
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none"))
    else:
        (x0, y0), (x1, y1) = path.get_extents().get_points()
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("g", gradient)
        im = ax.imshow(
            np.linspace(0.0, 1.0, 256)[None, :],
            extent=(x0, x1, y0, y1),
            cmap=cmap,
            aspect="auto",
            interpolation="bicubic",
            zorder=3,
        )
        patch = PathPatch(path, facecolor="none", edgecolor="none")
        ax.add_patch(patch)
        im.set_clip_path(patch)
    return path.get_extents().x1


def rule(ax, x0, x1, y, lw):
    xs = np.linspace(x0, x1, 400)
    for i in range(len(xs) - 1):
        t = i / (len(xs) - 2)
        c = (
            mix(BLUE, PURPLE, min(1.0, 2 * t))
            if t < 0.5
            else mix(PURPLE, PINK, 2 * t - 1)
        )
        ax.plot(
            xs[i : i + 2],
            [y, y],
            color=c,
            lw=lw,
            alpha=1.0 - 0.85 * t,
            solid_capstyle="butt",
        )


def canvas(w, h, y0=0.0):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(y0, y0 + h)
    ax.axis("off")
    return fig, ax


def logo():
    fig, ax = canvas(6.4, 1.55, 0.18)
    emblem(ax, 0.98, 0.98, 1.74)
    x = word(ax, "JAX", 2.05, 0.86, 0.80, BOLD, gradient=[BLUE, PURPLE])
    word(ax, "Vacua", x + 0.03, 0.86, 0.80, REGULAR, color=SLATE)
    word(
        ax,
        "STRING VACUA WITH JAX",
        2.09,
        0.40,
        0.205,
        REGULAR,
        color=MIST,
        spacing=0.05,
    )
    rule(ax, 2.09, 5.75, 0.27, 1.6)
    for ext, kw in (("png", {"dpi": 300}), ("svg", {"metadata": {"Date": None}})):
        fig.savefig(OUT / f"jaxvacua_logo.{ext}", transparent=True, **kw)
    plt.close(fig)


def icon():
    fig, ax = canvas(2.0, 2.0)
    emblem(ax, 1.0, 1.0, 1.86)
    fig.savefig(OUT / "jaxvacua_icon.png", transparent=True, dpi=128)
    plt.close(fig)


if __name__ == "__main__":
    logo()
    icon()
    print(
        "wrote",
        ", ".join(
            str(OUT / f)
            for f in ("jaxvacua_logo.png", "jaxvacua_logo.svg", "jaxvacua_icon.png")
        ),
    )
