#!/usr/bin/env python3
"""首页题图（深浅色各一份）。

只画结构：token 方块从左侧进入，穿过六段流程，右端变成扭矩。标题、副标题、
day 区间、进度这些页面上已经有真文字，不再往图里塞一遍——图里的字既不随页面
缩放，也选不中、搜不到。

用法：python scripts/make_hero.py
"""
import pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from figures import LIGHT, DARK, svg, text

PHASES = ["serving", "CUDA", "training", "VLM", "VLA", "WAM"]
W, H = 740, 168
BAND_Y, BAND_H = 52, 48


def build(p):
    # Site-only hero redraw: one solid rose band, neutral tokens and aligned
    # labels. Keep the six stage names and the source viewBox unchanged.
    light = p["fg"] == LIGHT["fg"]
    ink, secondary = ("#202122", "#555555") if light else ("#e0e0e0", "#aaaaaa")
    paper = "#fdfdf5" if light else "#1a1a1a"
    rose = "#816565" if light else "#c9a9a9"
    ink = f"var(--figure-ink, {ink})"
    secondary = f"var(--figure-secondary, {secondary})"
    paper = f"var(--figure-paper, {paper})"
    rose = f"var(--figure-accent, {rose})"
    x0, x1 = 118, 600
    seg = (x1 - x0) / len(PHASES)
    b = [f'<rect x="{x0}" y="{BAND_Y}" width="{x1 - x0}" height="{BAND_H}" rx="10" fill="{rose}"/>']

    for i, name in enumerate(PHASES):
        cx = x0 + seg * (i + .5)
        if i:
            b.append(f'<line x1="{x0 + seg * i}" y1="{BAND_Y + 8}" x2="{x0 + seg * i}" '
                     f'y2="{BAND_Y + BAND_H - 8}" stroke="{paper}" stroke-opacity=".45" stroke-width="1.4"/>')
        b.append(text(cx, BAND_Y + 31, name, 15, paper, anchor="middle", weight="700", cls="s"))

    # 左端：离散的 token 方块，逐个变实，汇入流程带
    for i, (dy, op) in enumerate([(-26, .35), (0, .6), (26, .9)]):
        y = BAND_Y + BAND_H / 2 + dy - 9
        b.append(f'<rect x="{30 + i * 14}" y="{y}" width="18" height="18" rx="4" '
                 f'fill="{ink}" opacity="{op}"/>')
        b.append(f'<path d="M{52 + i * 14} {y + 9}L{x0 - 6} {BAND_Y + BAND_H / 2}" '
                 f'stroke="{ink}" stroke-width="1.6" opacity="{op * .8:.2f}"/>')

    # 右端：扭矩，用一小段连线接上色带，别让它悬空
    cx, cy = x1 + 74, BAND_Y + BAND_H / 2
    b.append(f'<line x1="{x1}" y1="{cy}" x2="{cx - 30}" y2="{cy}" stroke="{rose}" stroke-width="3"/>')
    # 扭矩：3/4 圆弧 + 手画箭头。
    # 不用 marker：SVG 的 marker 默认按 stroke-width 缩放，线宽 5 时 9px 的箭头
    # 会被放大到 45px，变成一块糊掉的三角。
    # 圆弧留一个右侧缺口，箭头正好补在缺口上、指向顺时针方向，
    # 这样整个记号的视觉重心就在 (cx, cy)，和上方的 torque 标签对齐。
    r = 21
    b.append(f'<path d="M{cx + r} {cy - 5}A{r} {r} 0 1 1 {cx + 14.8:.1f} {cy - 14.8:.1f}" '
             f'fill="none" stroke="{rose}" stroke-width="5" stroke-linecap="round"/>')
    b.append(f'<path d="M{cx + r - 7} {cy - 13}L{cx + r + 7} {cy - 8}L{cx + r - 4} {cy + 4}z" '
             f'fill="{rose}"/>')

    # 副标题、天数这些页面上已有真文字，不在图里重复
    b.append(text(53, BAND_Y - 20, "tokens", 16, secondary, anchor="middle", weight="700", cls="s"))
    b.append(text(cx, BAND_Y - 20, "torque", 16, ink, anchor="middle", weight="700", cls="s"))
    result = svg(W, H, "".join(b), "", "从 token 到扭矩：serving、CUDA、training、VLM、VLA、WAM 六个阶段")
    # Raw light/dark SVGs remain readable in GitHub's <picture> too. Inline
    # copies receive CSS-variable colors from figure_theme.transform_svg.
    return re.sub(r"<style>.*?</style>", '<style>text{font-family:"DM Sans","Noto Sans SC","Noto Sans CJK SC",sans-serif}</style>', result, count=1)


def main():
    out = pathlib.Path(__file__).resolve().parent.parent / "site_src" / "assets"
    out.mkdir(parents=True, exist_ok=True)
    for suffix, pal in (("light", LIGHT), ("dark", DARK)):
        f = out / f"hero-{suffix}.svg"
        f.write_text(build(pal))
        print(f"  {f.name}  {f.stat().st_size} 字节")


if __name__ == "__main__":
    main()
