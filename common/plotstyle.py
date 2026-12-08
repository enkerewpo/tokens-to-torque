"""Course figure palette and matching DM Sans / Noto Sans CJK SC typography.

    from plotstyle import apply, NV, savefig
    apply()
    ax.plot(x, y, color=NV["green"])
    savefig(fig, "results/curve.png")  # also writes live-text curve.svg

Both font families must be installed, or supplied as .ttf/.otf/.ttc files in
T2T_PLOT_FONT_DIR (or apply(font_dir=...)). Missing fonts raise an error. No
font files are downloaded or installed by this module. SVG is the preferred
publication format; its live text can use the site's web fonts.

NV's historical keys remain available so existing course plotters inherit the
new palette without changes. "green" now means rose; "blue" and "amber" are
our muted slate and ochre supporting category colours.
"""
import os
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager


FIGURE_COLORS = {
    "light": {
        "paper": "#fdfdf5", "ink": "#202122", "secondary": "#555555",
        "rule": "#cccccc", "rose": "#816565",
        "slate": "#62747b", "ochre": "#8a775b",
    },
    "dark": {
        "paper": "#1a1a1a", "ink": "#e0e0e0", "secondary": "#aaaaaa",
        "rule": "#444444", "rose": "#c9a9a9",
        "slate": "#a4b4bd", "ochre": "#c2b18e",
    },
}
FONT_FAMILIES = ("DM Sans", "Noto Sans CJK SC")
NV = {}
PALETTE = []


def _set_palette(theme):
    colors = FIGURE_COLORS[theme]
    # Mutate these objects: callers may already have imported them directly.
    NV.update({
        "green": colors["rose"], "dark": colors["ink"],
        "gray": colors["secondary"], "light": colors["rule"],
        "blue": colors["slate"], "amber": colors["ochre"],
    })
    PALETTE[:] = [NV[key] for key in ("green", "dark", "blue", "amber", "gray")]
    return colors


_set_palette("light")


def _require_fonts(font_dir=None):
    directory = font_dir or os.environ.get("T2T_PLOT_FONT_DIR")
    if directory:
        directory = Path(directory).expanduser()
        if not directory.is_dir():
            raise RuntimeError(f"Plot font directory does not exist: {directory}")
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() in {".ttf", ".otf", ".ttc"}:
                font_manager.fontManager.addfont(path)
    found = {}
    for family in FONT_FAMILIES:
        try:
            path = font_manager.findfont(
                font_manager.FontProperties(family=[family]),
                fallback_to_default=False,
            )
        except ValueError as exc:
            raise RuntimeError(
                f"Required plot font '{family}' was not found. Install this "
                "family or set T2T_PLOT_FONT_DIR to a directory containing "
                "its .ttf/.otf/.ttc files. Font fallback is disabled."
            ) from exc
        actual = font_manager.FontProperties(fname=path).get_name()
        if actual != family:
            raise RuntimeError(f"Required plot font '{family}' resolved to '{actual}': {path}")
        found[family] = path
    return found


def apply(theme="light", *, font_dir=None):
    """Apply the shared style, failing before drawing if either font is absent.

    Returns the resolved font files for reproducible figure-generation logs.
    apply() remains compatible with existing course plot generators.
    """
    if theme not in FIGURE_COLORS:
        raise ValueError(f"Unknown figure theme: {theme!r}; expected 'light' or 'dark'")
    fonts = _require_fonts(font_dir)
    colors = _set_palette(theme)
    mpl.rcParams.update({
        "figure.facecolor": colors["paper"], "axes.facecolor": colors["paper"],
        "savefig.facecolor": colors["paper"],
        "font.family": list(FONT_FAMILIES), "font.sans-serif": list(FONT_FAMILIES),
        "text.color": colors["ink"], "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "axes.edgecolor": colors["ink"], "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": colors["rule"], "grid.linewidth": 0.6, "grid.alpha": 1.0,
        "axes.axisbelow": True,
        "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlecolor": colors["ink"],
        "axes.labelsize": 11, "axes.labelcolor": colors["ink"],
        "xtick.color": colors["ink"], "ytick.color": colors["ink"], "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.frameon": False, "legend.fontsize": 10,
        "lines.linewidth": 2.2, "lines.markersize": 5,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
    })
    return fonts


def savefig(fig, path, **kwargs):
    """Save a figure and provide a live-text SVG sidecar for PNG references."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, **kwargs)
    outputs = [path]
    if path.suffix.lower() == ".png":
        sidecar = path.with_suffix(".svg")
        fig.savefig(sidecar, **{**kwargs, "format": "svg"})
        outputs.append(sidecar)
    return outputs
