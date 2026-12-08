#!/usr/bin/env python3
"""把仓库里的 markdown 组装成 Quarto 站点源码（site_src/），并生成侧栏。

内容的唯一来源是根目录的 README/ROADMAP/SETUP/RESOURCES/AGENTS 和每天的
days/dayNN_*/README.md。site_src/ 下的 .md 全是生成物（已 gitignore），
手改会被下次构建覆盖。新增一天只要建 days/dayNN_topic/README.md。

源码用 GitHub alert 语法（`> [!NOTE]`），这样直接在 GitHub 上看仓库也正常；
这里把它转成 Quarto 的 callout。
"""
import html, pathlib, re, shutil, sys
from font_preview import build_fonts
from math_preview import build_math
from figure_theme import transform_svg

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "site_src"
GH = "https://github.com/enkerewpo/tokens-to-torque/blob/main"

TOP = {"README.md": "index.md", "ROADMAP.md": "roadmap.md", "SETUP.md": "setup.md",
       "RESOURCES.md": "resources.md", "AGENTS.md": "agents.md"}

ALERT = {"NOTE": "note", "TIP": "tip", "IMPORTANT": "important",
         "WARNING": "warning", "CAUTION": "caution"}


def inline_figure(svg: str, classes: str, alt: str = "", source_name: str = "") -> str:
    """Theme an inline copy; keep source geometry and text intact."""
    svg = transform_svg(svg, source_name)
    root = re.match(r"<svg\b[^>]*>", svg).group(0)
    decorated = re.sub(r'\s(?:width|height)="[^"]*"', "", root)
    decorated = re.sub(r'class="([^"]*)"', lambda m: f'class="{m.group(1)} {classes}"', decorated, count=1)
    if alt and "aria-label=" not in decorated:
        decorated = decorated[:-1] + f' role="img" aria-label="{html.escape(alt, quote=True)}">'
    return svg.replace(root, decorated, 1)


def inline_result_figures(text: str, source: pathlib.Path) -> str:
    """Use live-text SVG sidecars on the site while preserving README image URLs."""
    def replace(match):
        alt, rel = match.group(1), match.group(2)
        if not rel.startswith("results/"):
            return match.group(0)
        candidate = source.parent / rel
        if candidate.suffix.lower() == ".png":
            candidate = candidate.with_suffix(".svg")
        if candidate.suffix.lower() != ".svg" or not candidate.is_file():
            return match.group(0)
        return "```{=html}\n" + inline_figure(candidate.read_text(), "fig", alt) + "\n```"
    return re.sub(r"!\[([^\]]*)\]\((results/[^\s)]+\.(?:png|svg))\)", replace, text)


def alerts_to_callouts(text: str) -> str:
    """> [!WARNING] / > **标题** / > 正文   ->   ::: {.callout-warning title="标题"}"""
    out, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        m = re.match(r"^>\s*\[!(\w+)\]\s*$", lines[i])
        if not m:
            out.append(lines[i]); i += 1; continue
        kind = ALERT.get(m.group(1).upper(), "note")
        i += 1
        body = []
        while i < len(lines) and lines[i].startswith(">"):
            body.append(re.sub(r"^>\s?", "", lines[i]))
            i += 1
        title = ""
        if body and re.fullmatch(r"\*\*(.+)\*\*", body[0].strip()):
            title = re.fullmatch(r"\*\*(.+)\*\*", body[0].strip()).group(1)
            body = body[1:]
            while body and not body[0].strip():
                body = body[1:]
        head = f'::: {{.callout-{kind}'
        head += f' title="{title}"}}' if title else "}"
        out.append(head)
        out.extend(body)
        out.append(":::")
    return "\n".join(out)


def rewrite_links(text: str, in_day: bool, in_sub: bool = None) -> str:
    """in_day：文件在 days/ 下；in_sub：文件在任意一级子目录下（days/ 或 appendix/）。"""
    if in_sub is None:
        in_sub = in_day
    up = "../" if in_sub else ""
    text = re.sub(r"\]\((?:\.\./)*days/day(\d\d)_[a-z0-9-]+/(?:README\.md)?(#[^)]*)?\)",
                  lambda m: f"]({'' if in_day else up + 'days/'}day{m.group(1)}.md{m.group(2) or ''})", text)
    text = re.sub(r"\]\((?:\.\./)*appendix/([a-z0-9-]+)\.md(#[^)]*)?\)",
                  lambda m: f"]({up}appendix/{m.group(1)}.md{m.group(2) or ''})", text)
    text = re.sub(r"\]\((?:\.\./)*appendix/\)", f"]({up}appendix/index.md)", text)
    for src, dst in TOP.items():
        # 根目录那几篇：正文里可能写成 SETUP.md，也可能从 days/ 里写成 ../../SETUP.md
        text = re.sub(r"\]\((?:\.\./)*" + re.escape(src) + r"(#[^)]*)?\)",
                      lambda m, d=dst: f"]({up}{d}{m.group(1) or ''})", text)
    text = re.sub(r"\]\((?:\.\./)*(common/[^)]*|templates/[^)]*|scripts/[^)]*|LICENSE)\)",
                  lambda m: f"]({GH}/{m.group(1)})", text)
    # results/ 下的图片复制进站点本地引用；其余 code/ results/ 文件链到 GitHub
    # 交互式小组件（附录 D 的注意力热力图）：源文件里只放一个占位符，
    # 真正的 HTML 由 site_src/assets/ 下的文件在这里插进去。
    if "<!-- WIDGET: attn -->" in text:
        w = (SRC / "assets" / "attn-widget.html").read_text(encoding="utf-8")
        # 数据直接嵌进页面：靠 fetch 取的话，Quarto 扫不到这个引用、不会把
        # 文件拷进产物，本地用 file:// 打开也会被浏览器拦掉。
        w = w.replace("<!-- ATTN-DATA -->",
                      (SRC / "assets" / "attn-demo.json").read_text(encoding="utf-8"))
        # 用 ```{=html} 围栏包住：直接贴 HTML 的话，缩进 4 空格的那几行会被
        # markdown 当成代码块，标签就原样显示出来了。
        text = text.replace("<!-- WIDGET: attn -->", "```{=html}\n" + w + "\n```")

    # 插图直接内联进页面，不走 <img>：<img> 里的 SVG 是独立文档，拿不到页面
    # 用 CDN 加载的字体，图里的中文会掉回系统字体，和正文对不上。内联之后它
    # 用的就是页面的字体和字号，缩放也跟着正文走。外面套一个 .lightbox 的链接
    # 保留点开放大。
    def _inline_svg(m):
        dark, cls, alt, light = m.group(1), m.group(2), m.group(3), m.group(4)
        out = []
        for rel, variant in ((light, "light-content"), (dark, "dark-content")):
            f = SRC / rel
            if not f.exists():
                return m.group(0)
            svg = inline_figure(f.read_text(encoding="utf-8").strip(), f"{cls} {variant}", alt, f.name)
            out.append(svg)
        # 不套 <a>：Quarto 自带的 glightbox 会抢过去，把 .svg 当图片打开，
        # 那样又回到系统字体了。放大交给 assets/figzoom.html 里的浮层。
        return "```{=html}\n" + "\n".join(out) + "\n```"

    # 源文件里插图写成 <picture>（GitHub 原生支持按深浅色切图，属性不会当正文
    # 打印出来）；这里把它换成内联的两份 SVG，靠 .light-content/.dark-content 切换。
    text = re.sub(r'<picture>\s*<source media="\(prefers-color-scheme: dark\)" '
                  r'srcset="(?:\.\./)*site_src/(assets/[^"]+)">\s*'
                  r'<img class="([a-z]+)" alt="([^"]*)" src="(?:\.\./)*site_src/(assets/[^"]+)">\s*'
                  r'</picture>', _inline_svg, text)

    # 上面那条只处理插图（class="fig" / "hero"，会被内联成 SVG）。剩下的 <picture>
    # 不能原样留着：它按**系统**的深色偏好选图，而站点主题是页面自己切的，
    # 两者不一致时就会出现浅色页面配深色版图片。改成两张 img，交给 Quarto 的
    # .light-content / .dark-content 按站点主题显示。
    def _theme_imgs(m):
        dark, pre, light, post = m.group(1), m.group(2), m.group(3), m.group(4)
        return (f'<img class="light-content"{pre}src="{light}"{post}>'
                f'<img class="dark-content"{pre}src="{dark}"{post}>')

    text = re.sub(r'<picture>\s*<source media="\(prefers-color-scheme: dark\)" '
                  r'srcset="([^"]+)">\s*<img([^>]*?)src="([^"]+)"([^>]*?)>\s*</picture>',
                  _theme_imgs, text)

    # 图片资源在 site_src/assets/：源码里可能写成 site_src/… 或 ../site_src/…，
    # 统一改成相对站点的 assets/…（子目录页面要加 ../）
    text = re.sub(r"\]\((?:\.\./)*site_src/(assets/[^)]*)\)",
                  lambda m: f"]({up}{m.group(1)})", text)
    # 上面那条只管 markdown 的 ![]()。没走内联的 HTML 图片（比如 README 里的
    # Robonix 标志，它是单色路径，不需要内联字体）在这里改 src / srcset。
    text = re.sub(r'(srcset|src)="(?:\.\./)*site_src/(assets/[^"]+)"',
                  lambda m: f'{m.group(1)}="{up}{m.group(2)}"', text)
    text = re.sub(r"\]\((results/[^)]*\.(?:png|jpg|jpeg|svg|gif))\)",
                  lambda m: f"](assets/DAYDIR/{m.group(1)})", text)
    text = re.sub(r"\]\((code/[^)]*|results/[^)]*)\)",
                  lambda m: f"]({GH}/DAYDIR/{m.group(1)})", text)
    return text


SRC_CARD = re.compile(
    r"^\[(?P<label>[^\]]+)\]\((?P<url>https://github\.com/(?P<slug>[^)\s#]+)(?P<frag>#L[\d-]+L?\d*)?)\)\s*\n"
    r"(?P<code>```[a-z]*\n.*?\n```)", re.M | re.S)

# GitHub 的标记存在 assets/github-mark.svg 里，构建时读进来内联。
# 不写在这个文件里：SVG 的路径数据全是「数字加点」，会被隐私钩子当成 IP 拦下。
GH_MARK = (SRC / "assets" / "github-mark.svg").read_text(encoding="utf-8").strip()


def src_cards(text: str) -> str:
    """「一行 GitHub 链接 + 紧接着的代码块」包成一张源码卡片。

    源文件里写成普通链接，GitHub 上就是一个可点的文件名；站点上由这里包成
    带图标、路径和行号的卡片。两边都不需要额外插件。
    """
    def wrap(m):
        label, url, frag = m.group("label"), m.group("url"), m.group("frag") or ""
        head, _, name = label.rpartition("/")
        lines = frag.lstrip("#").replace("L", "").replace("-", " 到 ") if frag else ""
        parts = [f'<div class="srccard-head">{GH_MARK}',
                 f'<a class="srccard-path" href="{url}">']
        if head:
            parts.append(f'<span class="srccard-dir">{head}/</span>')
        parts.append(f'<span class="srccard-file">{name}</span></a>')
        if lines:
            parts.append(f'<span class="srccard-lines">第 {lines} 行</span>')
        parts.append(f'<a class="srccard-open" href="{url}">在 GitHub 打开</a></div>')
        # 代码块加行号，起始值取链接里的行号，和 GitHub 上一一对应
        code = m.group("code")
        start = re.match(r"#L(\d+)", frag)
        if start:
            code = re.sub(r"^```([a-z]*)",
                          lambda mm: '```{.%s .numberLines startFrom="%s"}'
                                     % (mm.group(1) or "default", start.group(1)),
                          code, count=1)
        return ('::: {.srccard}\n```{=html}\n' + "".join(parts) + "\n```\n\n"
                + code + "\n:::")
    return SRC_CARD.sub(wrap, text)


def write(path: pathlib.Path, content: str, written: set) -> None:
    """内容没变就不写，避免 preview 反复重渲染。"""
    written.add(path)
    if not path.exists() or path.read_text() != content:
        path.write_text(content)


def frontmatter(title: str, page_class: str = "") -> str:
    # YAML quotes are syntax; visible punctuation remains the source's text.
    title = title.replace('"', '\\"')
    classes = f'body-classes: {page_class}\n' if page_class else ""
    if page_class == "home-page":
        classes += "sidebar: false\n"
    return f'---\ntitle: "{title}"\n{classes}---\n\n'


def lesson_navigation(days, index):
    parts = ['\n\n```{=html}\n<nav class="lesson-pagination" aria-label="课程导航">']
    for step, label, cls in [(-1, "上一节", "previous"), (1, "下一节", "next")]:
        if 0 <= index + step < len(days):
            num, title = days[index + step]
            rel = "prev" if step < 0 else "next"
            parts.append(f'<a class="{cls}" rel="{rel}" href="day{num}.html"><span>{label}</span>{html.escape(title)}</a>')
    parts.append('</nav>\n```\n')
    return "\n".join(parts)


def source_link(src_rel: str) -> str:
    """页末指向真实源文件的链接。

    站点页面全是生成物，Quarto 自带的 repo-actions 会按页面自己的路径拼链接
    （index.md、days/day00.md），那些文件在仓库里不存在，点开是 404。
    """
    return (f'\n\n::: {{.source-link}}\n'
            f'[在 GitHub 上查看本页源文件]({GH}/{src_rel})\n:::\n')


def strip_h1(text: str):
    """Quarto 用 frontmatter 的 title 生成标题，正文里的 H1 要去掉，否则重复。"""
    m = re.search(r"^#\s+(.+)$", text, re.M)
    if not m:
        return None, text
    return m.group(1).strip(), text[:m.start()] + text[m.end():].lstrip("\n")


def process(path: pathlib.Path, in_day: bool, daydir: str = "", in_sub: bool = None) -> tuple[str, str]:
    text = inline_result_figures(path.read_text(), path)
    body = src_cards(alerts_to_callouts(rewrite_links(text, in_day, in_sub)))
    if daydir:
        body = body.replace("DAYDIR", daydir)
    title, body = strip_h1(body)
    return title or path.stem, body



def check_links(written: set[pathlib.Path]) -> int:
    """生成完之后走一遍所有内部 .md 链接，指不到文件的当场报出来。

    漏改一条链接不会让构建失败：Quarto 照样出页面，只是线上点开是 404。
    day 01 §5 那条 SETUP 链接就是这么带上线的。
    """
    n = 0
    for f in sorted(written):
        for link in re.findall(r"\]\(([^)\s#]+\.md)(?:#[^)]*)?\)", f.read_text(encoding="utf-8")):
            if link.startswith(("http://", "https://", "/")):
                continue
            if not (f.parent / link).resolve().exists():
                print(f"  链接指不到文件：{f.relative_to(SRC)} -> {link}")
                n += 1
    if n:
        print(f"  共 {n} 条坏链接，改 rewrite_links() 或改正文里的写法")
    return n


def main():
    # 注意：不要"先删光再重写"。quarto preview 在监听这些文件，
    # 删除到重写之间的空窗期会让它扫到文件消失并卡在 Render Error。
    # 改成先写新内容、最后再清理这一轮没生成的旧文件。
    (SRC / "days").mkdir(parents=True, exist_ok=True)
    (SRC / "appendix").mkdir(parents=True, exist_ok=True)
    written: set[pathlib.Path] = set()

    for src, dst in TOP.items():
        f = ROOT / src
        if not f.exists():
            continue
        title, body = process(f, in_day=False)
        # 首页的居中横幅在 Quarto 里由 frontmatter 接管，去掉原来的 <div>
        if dst == "index.md":
            body = re.sub(r'<div align="center">\n(.*?)\n</div>', r"\1", body, flags=re.S)
            # 「在线阅读」那行在站点上是指向本站，删掉；徽章保留
            body = "\n".join(l for l in body.split("\n")
                             if not l.startswith("**在线阅读："))
            # The hero already labels these stages. Keep README untouched.
            body = re.sub(r"(?m)^`serving`\s*·[^\n]*`agent`\s*\n+", "", body)
        page_class = {"index.md": "home-page", "roadmap.md": "roadmap-page"}.get(dst, "")
        write(SRC / dst, frontmatter(title, page_class) + body + source_link(src), written)

    days = []
    day_pages = []
    for d in sorted((ROOT / "days").iterdir()):
        readme = d / "README.md"
        m = re.match(r"day(\d\d)_(.+)", d.name)
        if not d.is_dir() or not readme.exists() or not m:
            continue
        num = m.group(1)
        title, body = process(readme, in_day=True, daydir=d.name)
        day_pages.append((num, frontmatter(title, "lesson-page") + body + source_link(f"days/{d.name}/README.md")))
        days.append((num, title))
        res = d / "results"
        if res.is_dir():
            dst = SRC / "days" / "assets" / d.name / "results"
            dst.mkdir(parents=True, exist_ok=True)
            for img in res.iterdir():
                if img.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg", ".gif"):
                    shutil.copy2(img, dst / img.name)

    for index, (num, content) in enumerate(day_pages):
        path = SRC / "days" / f"day{num}.md"
        write(path, content + lesson_navigation(days, index), written)

    apps = []
    for f in sorted((ROOT / "appendix").glob("*.md")):
        title, body = process(f, in_day=False, in_sub=True)
        write(SRC / "appendix" / f.name,
              frontmatter(title) + body + source_link(f"appendix/{f.name}"), written)
        apps.append((f.stem, title))
    apps.sort(key=lambda a: a[1])          # 按标题「附录 A/B/C」排序，而不是按文件名
    write(SRC / "appendix/index.md", frontmatter("附录") + "\n".join(
        f"- [{title}]({name}.md)" for name, title in apps) + "\n", written)

    overflow = (SRC / "assets/math-overflow.js").read_text()
    (SRC / "assets/math-overflow-generated.html").write_text("<script>\n" + overflow + "\n</script>\n")
    mono_specimen = build_fonts(SRC)
    math_config = build_math(SRC)
    comparison = SRC / "math-comparison.md"
    write(comparison, comparison.read_text() + mono_specimen, written)
    written.update(SRC.glob("math-comparison*.md"))
    tpl = (SRC / "_quarto.yml.tpl").read_text()
    entries = "\n".join(f"          - text: \"{t}\"\n            href: days/day{n}.md"
                        for n, t in days) or "          - text: (还没开始)\n            href: index.md"
    app_entries = "\n".join(f"          - text: \"{t}\"\n            href: appendix/{n}.md" for n, t in apps)
    (SRC / "_quarto.yml").write_text(tpl.replace("__DAYS__", entries).replace("__APPENDIX__", app_entries)
                                        .replace("__FIRST_DAY__", f"days/day{days[0][0]}.md" if days else "index.md")
                                        .replace("__MATH_CONFIG__", math_config))

    for stale in list(SRC.glob("*.md")) + list((SRC / "days").glob("*.md")) + list((SRC / "appendix").glob("*.md")):
        if stale not in written:
            stale.unlink()

    broken = check_links(written)
    print(f"site_src/ 生成完毕：{len(TOP)} 个顶层页 + {len(days)} 天 + {len(apps)} 个附录")
    for n, t in days:
        print(f"  day{n}  {t}")
    if broken:
        sys.exit(1)          # CI 在这里挡住坏链接，别等上线才发现


if __name__ == "__main__":
    sys.exit(main())
