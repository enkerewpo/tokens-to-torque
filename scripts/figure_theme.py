#!/usr/bin/env python3
"""Apply the website's presentation palette to SVG figures without rewriting sources.

Integration: call ``transform_svg(source_text, source_name)`` before inlining every course,
hero, or generated plot SVG, and load ``assets/figure-palette.css`` once. New
figures automatically take the same path; ``data-figure-font="code"`` on a text
node is an explicit opt-in for a literal code/tensor label. All other text uses
the site's sans faces. The return value is an SVG string, not an HTML wrapper.

The CLI only audits by default: ``python scripts/figure_theme.py --audit``.
``--inventory FILE`` writes a JSON inventory, including invariant checks and
source references. ``--output-dir DIR`` creates comparison copies there; it
never overwrites the input SVGs. The only intended geometry exception is the
separately authored homepage hero, before it reaches this transform.
"""
from __future__ import annotations

import argparse
import colorsys
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

SANS = '"DM Sans", "Noto Sans SC", "Noto Sans CJK SC", sans-serif'
MONO = 'var(--reading-mono, "Geist Mono"), "Noto Sans SC", monospace'
PALETTE = {
    "paper": ("#fdfdf5", "#1a1a1a"),
    "ink": ("#202122", "#e0e0e0"),
    "secondary": ("#555555", "#aaaaaa"),
    "rule": ("#cccccc", "#444444"),
    "accent": ("#816565", "#c9a9a9"),
    "slate": ("#62747b", "#a4b4bd"),
    "ochre": ("#8a775b", "#c2b18e"),
    "green": ("#56785a", "#9dbb98"),
    "blue": ("#507897", "#98b9d1"),
    "orange": ("#9e693a", "#d7a16b"),
}
NAMED_COLOR_FIGURES = frozenset({
    "fig-kv-cache", "fig-qwen-block", "fig-multihead-shapes",
    "fig-float-bits", "fig-svd", "fig-paged",
})
NAMED_COLORS = {"#76b900": "green", "#0074c8": "blue", "#f5a623": "orange"}


def uses_named_colors(source_name: str | Path) -> bool:
    """Only the six owner-approved diagrams use the named category hues."""
    return re.sub(r"-(?:light|dark)$", "", Path(source_name).stem) in NAMED_COLOR_FIGURES

# Both source variants map to the same semantic token. The page theme decides
# the resolved color, including when the figure is opened in the zoom dialog.
KNOWN_COLORS = {
    "#1a1a1a": "ink", "#202122": "ink", "#e8e8e8": "ink", "#e0e0e0": "ink",
    "#6b7280": "secondary", "#9aa1a9": "secondary", "#555555": "secondary", "#aaaaaa": "secondary",
    "#d7dbe0": "rule", "#3a404a": "rule", "#cccccc": "rule", "#444444": "rule",
    "#ffffff": "paper", "#242830": "paper", "#fdfdf5": "paper",
    "#f5f6f8": "surface", "#1e222a": "surface",
    "#edeff2": "track", "#2e333b": "track",
    "#76b900": "accent", "#0074c8": "slate", "#f5a623": "ochre",
    "#816565": "accent", "#c9a9a9": "accent", "#62747b": "slate", "#a4b4bd": "slate",
    "#8a775b": "ochre", "#c2b18e": "ochre",
}
COLOR_PROPERTIES = {"fill", "stroke", "color", "stop-color", "flood-color", "lighting-color"}
PRESENTATION_ATTRS = COLOR_PROPERTIES | {"font-family", "class", "style", "data-figure-theme", "data-figure-font"}
DECLARATION_RE = re.compile(r"(?P<prop>[\w-]+)\s*:\s*(?P<value>[^;{}]+)")
CODE_NAMES = {
    "fp32", "fp16", "bf16", "InputProcessor", "EngineCoreClient", "Scheduler",
    "OutputProcessor", "Request", "EngineCoreOutputs", "RMSNorm", "mlp",
}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _rgb(color: str) -> tuple[float, float, float] | None:
    named = {"black": "#000000", "white": "#ffffff", "red": "#ff0000", "green": "#008000", "blue": "#0000ff", "orange": "#ffa500", "purple": "#800080", "grey": "#808080", "gray": "#808080"}
    color = named.get(color.lower(), color.lower())
    if color.startswith("#"):
        h = color[1:]
        if len(h) in (3, 4):
            h = "".join(c * 2 for c in h)
        if len(h) in (6, 8):
            return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    match = re.fullmatch(r"rgba?\(\s*([\d.]+%?)[, ]+([\d.]+%?)[, ]+([\d.]+%?)(?:[, /]+[\d.]+%?)?\s*\)", color)
    if match:
        return tuple(float(v[:-1]) / 100 if v.endswith("%") else float(v) / 255 for v in match.groups())
    return None


def _theme_color(value: str, named_colors: bool = False) -> str:
    # Existing semantic variables, URLs, none, currentColor and transparent are
    # left intact. In particular, marker URLs and clip paths must not change.
    value = value.strip()
    if "var(" in value or "url(" in value:
        return value
    rgb = _rgb(value)
    if rgb is None:
        return value
    canonical = "#" + "".join(f"{round(c * 255):02x}" for c in rgb)
    role = NAMED_COLORS.get(canonical) if named_colors else None
    role = role or KNOWN_COLORS.get(canonical)
    if role is None:
        hue, sat, bright = colorsys.rgb_to_hsv(*rgb)
        if sat < .13 or max(rgb) - min(rgb) < .08:
            role = "paper" if bright > .94 else "rule" if bright > .69 else "secondary" if bright > .32 else "ink"
        elif .46 <= hue <= .73:
            role = "slate"
        elif .07 <= hue < .19:
            role = "ochre"
        else:
            role = "accent"
    themed = f"var(--figure-{role})"
    # Preserve authored alpha rather than silently making translucent rgba/hex
    # colors opaque. The original opacity attributes remain untouched as well.
    alpha = None
    if value.startswith("#") and len(value) in (5, 9):
        raw = value[-1] * 2 if len(value) == 5 else value[-2:]
        alpha = int(raw, 16) / 255
    elif value.lower().startswith("rgba("):
        raw = re.split(r"[, /]+", value[5:-1].strip())[-1]
        alpha = float(raw[:-1]) / 100 if raw.endswith("%") else float(raw)
    return themed if alpha is None or alpha == 1 else f"color-mix(in srgb, {themed} {alpha * 100:g}%, transparent)"


def _style(style: str, named_colors: bool = False) -> str:
    def declaration(match: re.Match) -> str:
        prop, value = match.group("prop"), match.group("value")
        if prop.lower() in COLOR_PROPERTIES:
            value = _theme_color(value, named_colors)
        elif prop.lower() == "font-family":
            value = SANS
        elif prop.lower() == "font":
            # Matplotlib may emit CSS font shorthand. Retain size, weight and
            # line-height, replacing only the family after the size token.
            value = re.sub(r"((?:[\d.]+(?:px|pt|em|rem|%))(?:/[^\s]+)?\s+).+$", lambda m: m.group(1) + SANS, value)
        return f"{prop}:{value}"
    return DECLARATION_RE.sub(declaration, style)


def is_code_label(value: str) -> bool:
    """Conservative classification: ordinary English and numeric axes stay sans."""
    value = value.strip()
    if re.search(r"[\u3400-\u9fff]", value):
        return False
    if value in CODE_NAMES:
        return True
    if re.fullmatch(r"(?:[A-Za-z]\w*\.)*[A-Za-z]\w*\([^\n]*\)", value):
        return True
    if re.fullmatch(r"[A-Za-z][A-Za-z\d]*_(?:[A-Za-z\d_]+)(?:\s+[A-Za-z]\w*)*", value):
        return True
    if re.fullmatch(r"(?:[A-Za-z]\w*\.)+[A-Za-z]\w*", value):
        return True
    if re.fullmatch(r"/[A-Za-z\d_/-]+", value):
        return True
    if re.fullmatch(r"(?:WAITING|RUNNING|PREEMPTED|FINISHED_[A-Z_]+)", value):
        return True
    if re.fullmatch(r"(?:[KQV]\d+|[qkv](?:\s+[qkv])+)", value):
        return True
    if re.fullmatch(r"\(?[\dTNBHDr, ×x]+\)?", value) and re.search(r"[,×x]", value):
        return True
    return False


def transform_svg(svg_text: str, source_name: str | Path = "") -> str:
    """Return a theme-aware SVG, preserving all content and geometry attributes.

    source_name opts the six approved diagrams into named green/blue/orange.
    XML parsing rejects malformed input loudly rather than quietly returning an
    unthemed figure. The transform is idempotent and does not change source files.
    """
    named_colors = uses_named_colors(source_name)
    root = ET.fromstring(svg_text)
    if _local(root.tag) != "svg":
        raise ValueError("Expected an SVG root")
    classes = root.get("class", "").split()
    if "t2t-themed" not in classes:
        classes.append("t2t-themed")
    root.set("class", " ".join(classes))
    root.set("data-figure-theme", "paper-rose-v1")
    # SVG's implicit black fill would otherwise stay black on a dark page.
    if "fill" not in root.attrib:
        root.set("fill", "var(--figure-ink)")
    for element in root.iter():
        tag = _local(element.tag)
        for prop in COLOR_PROPERTIES:
            if prop in element.attrib:
                element.set(prop, _theme_color(element.get(prop), named_colors))
        if "style" in element.attrib:
            element.set("style", _style(element.get("style"), named_colors))
        if "font-family" in element.attrib:
            element.set("font-family", SANS)
        if tag == "style" and element.text:
            element.text = _style(element.text, named_colors)
        if tag in {"text", "tspan"}:
            classes = [c for c in element.get("class", "").split() if c not in {"t2t-figure-label", "t2t-figure-code"}]
            override = element.get("data-figure-font")
            code = override == "code" or (override != "sans" and is_code_label("".join(element.itertext())))
            classes.append("t2t-figure-code" if code else "t2t-figure-label")
            element.set("class", " ".join(classes))
    result = ET.tostring(root, encoding="unicode")
    assert_invariants(svg_text, result, named_colors=named_colors)
    return result


def _snapshot(svg_text: str, named_colors: bool = False) -> list:
    """Compare every element, text/tail node and nonpresentation attribute.

    Embedded CSS may only alter colors/font families. Its remaining rules are
    checked separately by normalizing those declarations, rather than omitting
    the stylesheet wholesale from the invariant check.
    """
    result = []
    root = ET.fromstring(svg_text)
    for element in root.iter():
        attrs = {k: v for k, v in element.attrib.items() if k not in PRESENTATION_ATTRS}
        text = element.text
        if _local(element.tag) == "style" and text:
            text = _style(text, named_colors)
        style = _style(element.get("style", ""), named_colors)
        result.append((_local(element.tag), attrs, text, element.tail, style))
    return result


def assert_invariants(before: str, after: str, *, named_colors: bool = False) -> None:
    """Fail if any figure text, number, geometry or nonpresentation data changes."""
    if _snapshot(before, named_colors) != _snapshot(after, named_colors):
        raise AssertionError("SVG transform changed text, geometry or nonpresentation attributes")


def inventory(repo: Path, output_dir: Path | None = None) -> list[dict]:
    paths = sorted((repo / "site_src/assets").glob("fig-*.svg"))
    paths += sorted((repo / "site_src/assets").glob("hero-*.svg"))
    paths += sorted((repo / "days").glob("*/results/*.svg"))
    paths += sorted((repo / "appendix").rglob("*.svg"))
    references = list(repo.glob("days/*/README.md")) + list((repo / "appendix").glob("*.md")) + [repo / "README.md"]
    reference_texts = [(p, p.read_text()) for p in references]
    records = []
    for path in paths:
        source = path.read_text()
        themed = transform_svg(source, path)
        assert themed == transform_svg(themed, path), f"Non-idempotent: {path}"
        root = ET.fromstring(themed)
        labels = ["".join(e.itertext()) for e in root.iter() if _local(e.tag) == "text"]
        uses = []
        for ref, content in reference_texts:
            for number, line in enumerate(content.splitlines(), 1):
                if path.name in line:
                    uses.append(f"{ref.relative_to(repo)}:{number}")
        records.append({"kind": "svg", "source": str(path.relative_to(repo)), "references": uses,
                        "label": root.get("aria-label", ""), "text_nodes": len(labels),
                        "text_sha256": hashlib.sha256(json.dumps(labels, ensure_ascii=False).encode()).hexdigest(),
                        "invariants": "all text, numbers and nonpresentation attributes unchanged",
                        "monospace": ["".join(e.itertext()) for e in root.iter() if _local(e.tag) == "text" and "t2t-figure-code" in e.get("class", "")],
                        "before": str(path.relative_to(repo)), "after": str(path.relative_to(repo))})
        if output_dir is not None:
            destination = output_dir / path.relative_to(repo)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(themed)
    widget = repo / "site_src/assets/attn-widget.html"
    if widget.exists():
        content = widget.read_text()
        visible = re.sub(r"<(?:script|style)\b[^>]*>.*?</(?:script|style)>", "", content, flags=re.S)
        text = re.sub(r"<[^>]+>", "", visible).strip()
        refs = [f"{p.relative_to(repo)}:{n}" for p, body in reference_texts
                for n, line in enumerate(body.splitlines(), 1) if "WIDGET: attn" in line]
        records.append({"kind": "interactive-heatmap", "source": str(widget.relative_to(repo)),
                        "references": refs, "label": "真实的注意力权重", "text_nodes": 0,
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "invariants": "See evidence/widget-presentation-check.json: markup, visible text, layout declarations, data and non-color JS unchanged",
                        "monospace": [], "before": str(widget.relative_to(repo)), "after": str(widget.relative_to(repo))})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    records = inventory(Path(__file__).resolve().parent.parent, args.output_dir)
    if args.inventory:
        args.inventory.parent.mkdir(parents=True, exist_ok=True)
        args.inventory.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    print(f"{sum(r['kind'] == 'svg' for r in records)} SVG assets: text/number/geometry invariants and idempotence passed")
    print(f"{sum(r['kind'] != 'svg' for r in records)} interactive heatmap inventoried (separate presentation check)")
    print(f"{sum(r['text_nodes'] for r in records)} text nodes audited")


if __name__ == "__main__":
    main()
