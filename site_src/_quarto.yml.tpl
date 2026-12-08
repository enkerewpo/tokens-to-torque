project:
  type: website
  output-dir: _site
  # 只在 SCSS 的 url() 里出现的资源，Quarto 不会自动收集，要显式声明
  resources:
    - assets/*.svg
    - assets/math-*
  render:
    - "*.md"
    - "days/*.md"
    - "appendix/*.md"

website:
  title: "tokens → torque"
  description: "An embodied-AI stack from scratch — 72 days, 2 hours a day, on a Jetson."
  site-url: https://enkerewpo.github.io/tokens-to-torque/
  repo-url: https://github.com/enkerewpo/tokens-to-torque
  favicon: assets/favicon.svg
  search:
    location: navbar
    type: overlay
  navbar:
    title: "tokens → torque"
    pinned: true
    left:
      - text: 教程
        icon: book
        href: __FIRST_DAY__
      - text: 课表
        icon: calendar3
        href: roadmap.md
      - text: 环境搭建
        icon: tools
        href: setup.md
      - text: 精选材料
        icon: bookmark
        href: resources.md
    right:
      - icon: github
        href: https://github.com/enkerewpo/tokens-to-torque
        aria-label: GitHub
  sidebar:
    style: floating
    collapse-level: 2
    contents:
      - text: 首页
        href: index.md
      - section: 教程
        contents:
__DAYS__
      - section: 附录
        href: appendix/index.md
        contents:
__APPENDIX__
  # 每页底部挂 GitHub Discussions 评论（giscus）。ID 是 GraphQL 查出来的，
  # 分类用 Announcements：只有维护者能在那里开帖，giscus 才不会匹配到路人开的帖。
  comments:
    giscus:
      repo: enkerewpo/tokens-to-torque
      repo-id: R_kgDOUNy35Q
      category: Announcements
      category-id: DIC_kwDOUNy35c4DFIB2
      mapping: pathname
      reactions-enabled: true
      input-position: top
      loading: lazy
      language: zh-CN
      theme:
        light: light
        dark: dark_dimmed
  page-footer:
    left: "tokens → torque · [wheatfox](https://www.oscommunity.cn)"
    right: "[MIT 许可证](https://github.com/enkerewpo/tokens-to-torque/blob/main/LICENSE) · [Quarto](https://quarto.org)"

format:
  html:
    css: [assets/figure-palette.css, assets/math-overflow.css]
    lightbox: auto
    from: markdown+autolink_bare_uris+emoji
    theme:
      light: [cosmo, assets/custom.scss]
      dark: [cosmo, assets/custom-dark.scss]
    grid:
      sidebar-width: 270px
      body-width: 880px
      margin-width: 210px
      gutter-width: 2.5rem
    # 主题三态（跟随系统 / 浅色 / 深色）。Quarto 自己默认写死浅色，见 assets/theme-head.html
    include-in-header:
      - assets/fonts-generated.html
      - assets/theme-head.html
    include-after-body:
      - assets/header-icons.html
      - assets/theme-body.html
      - assets/math-overflow-generated.html
      - assets/figzoom.html
    toc: true
    toc-depth: 2
    toc-title: 目录
    toc-expand: 2
    number-sections: false
    anchor-sections: true
    code-copy: true
    code-overflow: scroll
    code-line-numbers: true
    highlight-style:
      light: github
      dark: github-dark
__MATH_CONFIG__
    link-external-newwindow: true
    lang: zh-Hans

language:
  section-title-footnotes: 参考文献
  toc-title-document: 目录
