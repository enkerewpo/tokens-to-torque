"""Generate isolated math font specimens; leave the published renderer unchanged.

build_math(site_src) returns the indented HTML-format YAML for __MATH_CONFIG__.
Generated specimen pages deliberately disable search and never enter navigation.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CDN = "https://cdn.jsdelivr.net/npm/"
MATHJAX_VERSION = "4.0.0"
KATEX_VERSION = "0.19.1"
CANDIDATES = {"katex": "KaTeX", "mathjax-newcm": "MathJax · New Computer Modern",
              "mathjax-fira": "MathJax · Fira Math", "mathjax-stix2": "MathJax · STIX Two Math"}
# Literal excerpts are checked against the source on every build. Line links are
# computed rather than stored, so a nearby tutorial edit cannot stale the links.
SAMPLES = [
    ("LoRA 前向", "days/day00_lora-quickstart/README.md", False,
     r"\mathbf{y} = W_0\mathbf{x} + \frac{\alpha}{r}B(A\mathbf{x})", "前向变成 ", "。原来的路径照常计算。"),
    ("延迟关系", "days/day01_vllm-first-serve/README.md", True,
     r"\text{E2E} \;\approx\; \text{TTFT} + \text{TPOT} \times (N - 1)", "", ""),
    ("矩阵与列向量", "appendix/linear-algebra.md", True,
     r"\begin{pmatrix}1&2\\3&4\\5&6\end{pmatrix}\begin{pmatrix}x_1\\x_2\end{pmatrix}" "\n"
     r"= x_1\begin{pmatrix}1\\3\\5\end{pmatrix} + x_2\begin{pmatrix}2\\4\\6\end{pmatrix}", "", ""),
    ("softmax", "appendix/transformer.md", True,
     r"p_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}},\qquad i = 1,\dots,V", "", ""),
    ("残差连接与中文", "appendix/transformer.md", True,
     r"\mathbf{h} \leftarrow \mathbf{h} + \text{某个模块}(\mathbf{h})", "", ""),
    ("注意力", "appendix/transformer.md", True,
     r"\text{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right)V", "", ""),
    ("优化器行内公式", "appendix/optimizers.md", False,
     r"\mathcal{L}(\theta)=\theta^2", "手算两步：", "，以下公式沿用原文的参数记号。"),
    ("Adam 多行更新", "appendix/optimizers.md", True,
     r"\begin{aligned}" "\n"
     r"m_t&=\beta_1 m_{t-1}+(1-\beta_1)\,g_t\\" "\n"
     r"v_t&=\beta_2 v_{t-1}+(1-\beta_2)\,g_t^2\\" "\n"
     r"\hat m_t&=\frac{m_t}{1-\beta_1^t},\qquad \hat v_t=\frac{v_t}{1-\beta_2^t}\\" "\n"
     r"\theta_t&=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}" "\n"
     r"\end{aligned}", "", ""),
]


def _put(path: Path, text: str) -> None:
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def _samples() -> list[dict]:
    out = []
    for title, source, display, tex, before, after in SAMPLES:
        body = (ROOT / source).read_text()
        if tex not in body:
            raise ValueError(f"Math comparison excerpt no longer matches {source}: {title}")
        line = body[:body.index(tex)].count("\n") + 1
        end = line + tex.count("\n")
        url = f"https://github.com/enkerewpo/tokens-to-torque/blob/main/{source}#L{line}-L{end}"
        local = "../days/day" + source.split("/")[1][3:5] + ".html" if source.startswith("days/") else "../" + source.replace(".md", ".html")
        out.append(dict(title=title, source=source, line=line, endLine=end, sourceUrl=url,
                        courseUrl=local, display=display, tex=tex, before=before, after=after))
    return out


def _mathjax_config(key: str) -> dict:
    """Use matching font aliases for the component and its dynamic ranges.

    The v4 font components use [mathjax-fira] (etc.) internally. An absolute
    output.font URL gives the loader a different alias, so dynamic ranges would
    otherwise fall back to a nonexistent path inside the main mathjax package.
    """
    font = f"{CDN}@mathjax/{key}-font@{MATHJAX_VERSION}"
    return {
        "loader": {"paths": {key: font}},
        "output": {
            "font": key,
            "fontPath": f"{CDN}@mathjax/%%FONT%%-font@{MATHJAX_VERSION}",
            "displayOverflow": "scroll",
            "mtextInheritFont": True,
        },
        "chtml": {
            "dynamicPrefix": f"{font}/chtml/dynamic",
            "fontURL": f"{font}/chtml/woff2",
        },
    }


def _specimen(key: str, samples: list[dict], fonts: str) -> str:
    sections = []
    for n, sample in enumerate(samples, 1):
        tex = html.escape(sample["tex"])
        formula = f'<span class="math-sample {"display" if sample["display"] else "inline"}" data-display="{str(sample["display"]).lower()}">{tex}</span>'
        sections.append(f'''<section class="specimen"><h2>{n:02d} / {sample['title']}</h2>
<p class="source"><a href="{sample['courseUrl']}" target="_top">课程原页</a> · <a href="{sample['sourceUrl']}" target="_blank" rel="noopener">{sample['source']} · L{sample['line']}–{sample['endLine']}</a></p>
<div class="formula-line">{sample['before']}{formula}{sample['after']}</div></section>''')
    data = json.dumps(dict(renderer=key, label=CANDIDATES[key], mathjaxVersion=MATHJAX_VERSION,
                           katexVersion=KATEX_VERSION,
                           mathjaxConfig=None if key == "katex" else _mathjax_config(key)), ensure_ascii=False)
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex, nofollow">
<title>{CANDIDATES[key]} · 数学排版比较</title>
{fonts}
<link rel="stylesheet" href="math-preview.css">
<link rel="stylesheet" href="math-overflow.css">
<script>window.mathSpecimen={data};</script>
<script src="math-overflow.js" defer></script>
<script src="math-preview.js" defer></script></head><body>
<header><p class="eyebrow">MATH TYPE SPECIMEN</p><h1>{CANDIDATES[key]}</h1>
<p>同一组课程公式。包含行内公式、矩阵、多行推导和中文。</p>
<p id="math-status" role="status">正在加载数学排版…</p></header>
<main>{''.join(sections)}</main>
<footer>依赖：{'KaTeX '+KATEX_VERSION if key == 'katex' else 'MathJax '+MATHJAX_VERSION+' / '+key+'-font '+MATHJAX_VERSION}。公式为原文摘录，周围文字仅用于检查混排。</footer>
</body></html>'''


def build_math(src: Path) -> str:
    """Generate specimens and return a four-space-indented Quarto YAML block."""
    src = Path(src)
    config = json.loads((src / "math-config.json").read_text())
    renderer = config["renderer"]
    if renderer not in CANDIDATES:
        raise ValueError(f"Unknown math renderer {renderer!r}; choose {', '.join(CANDIDATES)}")
    samples = _samples()
    # Font includes are shared with the real site. Resolve any site-relative
    # paths from the assets directory, while leaving remote URLs untouched.
    fonts = (src / "assets/fonts-generated.html").read_text().replace('href="assets/', 'href="')
    for key in CANDIDATES:
        _put(src / "assets" / f"math-{key}.html", _specimen(key, samples, fonts))
    _put(src / "assets/math-sources.json", json.dumps(samples, ensure_ascii=False, indent=2) + "\n")
    options = "".join(f'<option value="{key}">{label}</option>' for key, label in CANDIDATES.items())
    links = " · ".join(f'<a href="assets/math-{key}.html" target="_blank" rel="noopener">{label}</a>' for key, label in CANDIDATES.items())
    page = f'''---
title: "数学排版比较"
search: false
toc: false
sidebar: false
comments: false
page-layout: full
body-classes: comparison-page
---

课程仍使用 KaTeX。下面四种方案使用相同的八组原文公式。每个方案在独立页面中加载，避免字体或渲染器互相影响。

```{{=html}}
<div class="math-controls"><label for="math-candidate">渲染方案</label> <select id="math-candidate">{options}</select> <label for="math-theme">主题</label> <select id="math-theme"><option value="auto">跟随页面</option><option value="light">浅色</option><option value="dark">深色</option></select></div>
<p class="math-direct-links">独立查看：{links}</p>
<iframe id="math-preview-frame" title="数学排版候选方案" src="assets/math-katex.html" style="display:block;width:100%;height:2100px;border:0;" loading="eager"></iframe>
<script src="assets/math-host.js"></script>
```

依赖固定为 KaTeX {KATEX_VERSION}、MathJax {MATHJAX_VERSION} 及各字体包 {MATHJAX_VERSION}。切换站点方案只需修改 `site_src/math-config.json` 的 `renderer` 一行，再重新构建。

MathJax 的字体与溢出设置见 [字体文档](https://docs.mathjax.org/en/v4.0/output/fonts.html)和[输出选项](https://docs.mathjax.org/en/v4.0/options/output/index.html)。加载时间受网络、缓存和设备影响。比较时应记录浏览器实测值，并区分冷缓存和热缓存。
'''
    _put(src / "math-comparison.md", page)
    # Every possible choice has its own bootstrap. Quarto emits Pandoc's usual
    # MathJax delimiters but loads this local bootstrap instead of a second CDN.
    for key in CANDIDATES:
        if key == "katex":
            continue
        options = _mathjax_config(key)
        options["tex"] = {"inlineMath": [[r"\(", r"\)"]], "displayMath": [[r"\[", r"\]"]]}
        bootstrap = f'''/* Generated by scripts/math_preview.py; font choice is in math-config.json. */
window.MathJax = {json.dumps(options, ensure_ascii=False)};
(function(){{ const s=document.createElement('script');s.src='{CDN}mathjax@{MATHJAX_VERSION}/tex-chtml-nofont.js';s.async=true;document.head.appendChild(s); }})();
'''
        _put(src / "assets" / f"math-site-{key}.js", bootstrap)
    if renderer == "katex":
        return f"    html-math-method:\n      method: katex\n      url: {CDN}katex@{KATEX_VERSION}/dist/"
    return f"    html-math-method:\n      method: mathjax\n      url: assets/math-site-{renderer}.js"


if __name__ == "__main__":
    print(build_math(ROOT / "site_src"))
