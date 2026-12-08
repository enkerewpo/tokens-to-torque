"""Generate Week 1 light/dark SVG figures from cleaned measurements.

Shares the concept figures' SVG helpers and build-time palette transform.
Ranges are observed extrema, not confidence intervals. No CSV is modified.
"""
from __future__ import annotations
import argparse
import csv
import math
import statistics
from collections import defaultdict
from html import escape
from pathlib import Path
from figures import LIGHT, DARK, svg, text, fs

ROOT = Path(__file__).resolve().parent.parent
W = 760
ACCENT, SLATE, OCHRE = '#816565', '#62747b', '#8a775b'


def rows(root, day, filename='results.csv'):
    directory, = (root / 'days').glob(f'day{day}_*')
    with (directory / 'results' / filename).open(newline='') as stream:
        return list(csv.DictReader(stream))


class Plot:
    def __init__(self, palette, height, title, subtitle):
        self.p, self.height, self.body = palette, height, []
        self.label(24, 29, title, weight='700')
        self.label(24, 53, subtitle, small=True)

    def label(self, x, y, value, small=False, color=None, **kw):
        self.body.append(text(x, y, escape(str(value)), fs(W, .86 if small else 1),
                              color or self.p['fg'], **kw))

    def line(self, x1, y1, x2, y2, color=None, width=1.2, dash=False):
        extra = ' stroke-dasharray="5 4"' if dash else ''
        self.body.append(f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" '
                         f'fill="none" stroke="{color or self.p["line"]}" stroke-width="{width}"{extra}/>')

    def dot(self, x, y, color, hollow=False, radius=4):
        self.body.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" '
                         f'fill="{self.p["box"] if hollow else color}" stroke="{color}" stroke-width="1.8"/>')

    def rect(self, x, y, width, height, color, hollow=False):
        self.body.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
                         f'fill="{self.p["box"] if hollow else color}" stroke="{color}" stroke-width="1.2"/>')

    def axes(self, x, y, width, height, xlim, ylim, xticks, yticks, logx=False):
        low, high = [math.log10(v) for v in xlim] if logx else xlim
        sx = lambda v: x + ((math.log10(v) if logx else v) - low) / (high - low) * width
        sy = lambda v: y + height - (v - ylim[0]) / (ylim[1] - ylim[0]) * height
        for value in yticks:
            self.line(x, sy(value), x + width, sy(value))
            self.label(x - 10, sy(value) + 5, f'{value:g}', small=True, anchor='end')
        self.line(x, y, x, y + height)
        for value in xticks:
            self.line(sx(value), y + height, sx(value), y + height + 5)
            self.label(sx(value), y + height + 23, f'{value:g}', small=True, anchor='middle')
        return sx, sy

    def finish(self, label):
        return svg(W, self.height, ''.join(self.body), label=label)


def cache_measured(root, p):
    data = rows(root, '03')
    q = Plot(p, 470, '[Spark] 缓存池：按布局推导与张量实测', '六次独立启动；横轴从零开始，单位 GiB')
    x0, scale = 198, 20
    for tick in (0, 5, 10, 15, 20, 25):
        q.line(x0 + tick * scale, 88, x0 + tick * scale, 410)
        q.label(x0 + tick * scale, 434, tick, small=True, anchor='middle')
    for i, row in enumerate(data):
        y = 99 + i * 51
        predicted = int(row['predicted_pool_bytes']) / 2**30
        measured = int(row['measured_pool_bytes']) / 2**30
        assert int(row['group_width']) * int(row['num_blocks']) * int(row['page_bytes']) == int(row['predicted_pool_bytes'])
        assert row['predicted_pool_bytes'] == row['measured_pool_bytes']
        q.label(x0 - 12, y + 17, f'{row["max_model_len"]} / {row["utilization"]} / R{row["repeat"]}', small=True, anchor='end')
        q.rect(x0, y, predicted * scale, 10, SLATE, hollow=True)
        q.rect(x0, y + 15, measured * scale, 10, ACCENT)
        q.label(x0 + measured * scale + 7, y + 23, f'{measured:.3f}', small=True)
    q.rect(25, 451, 16, 8, SLATE, hollow=True)
    q.label(48, 459, '布局推导', small=True)
    q.rect(152, 451, 16, 8, ACCENT)
    q.label(176, 459, '实测存储', small=True)
    q.label(340, 459, '组宽 × 块数 × 页字节；不含模型权重', small=True)
    return q.finish('三组长度与预算配置各启动两次，推导缓存池与实测字节完全相等')


def concurrency_results(root, p):
    groups = defaultdict(list)
    for row in rows(root, '04'):
        groups[int(row['concurrency'])].append(row)
    q = Plot(p, 730, '[Spark] 并发提高后，吞吐与延迟如何变化', '每个并发两次运行；空心点 R1，实心点 R2，竖线连接同组实测范围')
    specs = [('output_tok_s', '输出吞吐 / token/s', 450, [0, 150, 300, 450]),
             ('p95_ttft_ms', 'P95 TTFT / ms', 10000, [0, 2500, 5000, 7500, 10000]),
             ('p95_tpot_ms', 'P95 TPOT / ms', 160, [0, 40, 80, 120, 160])]
    for panel, (metric, title, maximum, ticks) in enumerate(specs):
        top = 103 + panel * 207
        q.label(85, top - 15, title)
        sx, sy = q.axes(85, top, 620, 140, (-.2, 3.2), (0, maximum), [], ticks)
        for index, (concurrency, samples) in enumerate(sorted(groups.items())):
            vals = [float(row[metric]) for row in samples]
            x = sx(index)
            q.line(x, sy(min(vals)), x, sy(max(vals)), SLATE, 2)
            for repeat, value in enumerate(vals):
                q.dot(x + (-4 if repeat == 0 else 4), sy(value), ACCENT, hollow=repeat == 0)
            q.label(x, top + 163, f'C={concurrency}', small=True, anchor='middle')
    q.label(85, 719, '64 条正式请求 / 轮；图中的连线不表示置信区间', small=True)
    return q.finish('四个并发配置的吞吐、P95 TTFT 和 P95 TPOT；保留 C16 两轮的明显差异')


def latency_throughput(root, p):
    groups = defaultdict(list)
    for row in rows(root, '04'):
        groups[int(row['concurrency'])].append(row)
    q = Plot(p, 680, '[Spark] 延迟门槛与输出吞吐', '小点为逐轮实测；大空心点为均值，连线为均值的 Pareto 前沿')
    specs = [('p95_ttft_ms', 'P95 TTFT / ms（对数轴）', (100, 12000), [100, 300, 1000, 3000, 10000], 1000, True),
             ('p95_tpot_ms', 'P95 TPOT / ms', (60, 160), [60, 80, 100, 120, 140, 160], 80, False)]
    for index, (metric, title, xlim, xticks, gate, logx) in enumerate(specs):
        top = 100 + index * 273
        sx, sy = q.axes(85, top, 620, 175, xlim, (0, 450), xticks, [0, 150, 300, 450], logx)
        q.label(85, top - 15, '输出吞吐 / token/s', small=True)
        q.line(sx(gate), top, sx(gate), top + 175, OCHRE, 1.6, dash=True)
        q.label(sx(gate) + 8, top + 17, f'门槛 {gate} ms', small=True)
        points = []
        for concurrency, samples in sorted(groups.items()):
            xs = [float(row[metric]) for row in samples]
            ys = [float(row['output_tok_s']) for row in samples]
            mx, my = statistics.mean(xs), statistics.mean(ys)
            points.append((mx, my, concurrency))
            q.line(sx(min(xs)), sy(my), sx(max(xs)), sy(my), SLATE)
            q.line(sx(mx), sy(min(ys)), sx(mx), sy(max(ys)), SLATE)
            for x, y in zip(xs, ys):
                q.dot(sx(x), sy(y), SLATE, radius=3)
        frontier = sorted((x, y, c) for x, y, c in points if not any(
            x2 <= x and y2 >= y and (x2 < x or y2 > y) for x2, y2, _ in points))
        for a, b in zip(frontier, frontier[1:]):
            q.line(sx(a[0]), sy(a[1]), sx(b[0]), sy(b[1]), ACCENT, 1.8)
        for x, y, concurrency in points:
            q.dot(sx(x), sy(y), ACCENT, hollow=True, radius=5)
            dx = -10 if index == 1 and concurrency == 64 else 10
            q.label(sx(x) + dx, sy(y) - 10, f'C={concurrency}', small=True,
                    anchor='end' if dx < 0 else 'start', halo=p['box'])
        q.label(395, top + 222, title, anchor='middle')
    q.label(24, 638, '须同时通过两项延迟门槛，并逐轮检查失败数与整段温度。', small=True)
    q.label(24, 662, '范围线是两次观测的最小值到最大值；均值前沿不能替代逐轮验收。', small=True)
    return q.finish('day04 测量的吞吐与两种延迟关系，TTFT 1000毫秒与 TPOT 80毫秒门槛')


def round_spread(root, p):
    data = rows(root, '05')
    q = Plot(p, 640, '[Spark] 相同配置连续测三轮', '各面板纵轴均已放大；点为逐轮结果，虚线为三轮算术均值')
    specs = [('output_tok_s', '输出吞吐 / token/s', (52.2, 52.5), [52.2, 52.3, 52.4, 52.5], 3),
             ('p95_ttft_ms', 'P95 TTFT / ms', (305, 325), [305, 310, 315, 320, 325], 2),
             ('p95_tpot_ms', 'P95 TPOT / ms', (74.5, 75.5), [74.5, 75, 75.5], 3),
             ('p95_e2el_ms', 'P95 E2E / ms', (9770, 9840), [9770, 9800, 9840], 2)]
    for i, (metric, title, ylim, ticks, precision) in enumerate(specs):
        x, y = 85 + (i % 2) * 370, 112 + (i // 2) * 255
        q.label(x, y - 25, title)
        sx, sy = q.axes(x, y, 240, 150, (.7, 3.3), ylim, [1, 2, 3], ticks)
        vals = [float(r[metric]) for r in data]
        mean = statistics.mean(vals)
        q.line(x, sy(mean), x + 240, sy(mean), SLATE, dash=True)
        for repeat, value in enumerate(vals, 1):
            q.dot(sx(repeat), sy(value), ACCENT)
            q.label(sx(repeat), sy(value) - 11, f'{value:.{precision}f}', small=True, anchor='middle')
        q.label(x + 120, y + 199, '轮次', small=True, anchor='middle')
    q.label(24, 613, '吞吐 CV = 0.2232%；各轮 P95 的均值不等于合并请求后的 P95。', small=True)
    return q.finish('三轮相同配置的吞吐与延迟分布，显示每个观测值与均值，纵轴均不从零开始')


def validation_results(root, p):
    data = rows(root, '06')
    q = Plot(p, 490, '[Spark] C=4 的两轮较长验证', '每轮 248 条正式请求；两轮均零失败，横轴均从零开始')
    specs = [('output_tok_s', '输出吞吐 / token/s', 60, None),
             ('p95_ttft_ms', 'P95 TTFT / ms', 1100, 1000),
             ('p95_tpot_ms', 'P95 TPOT / ms', 90, 80)]
    for i, (metric, title, maximum, gate) in enumerate(specs):
        top = 103 + i * 124
        q.label(24, top - 13, title)
        x0, width = 100, 570
        for j, row in enumerate(data):
            value = float(row[metric])
            y = top + j * 30
            q.label(x0 - 15, y + 15, f'R{j+1}', small=True, anchor='end')
            q.rect(x0, y, value / maximum * width, 18, ACCENT if j == 0 else SLATE)
            q.label(x0 + width + 10, y + 15, f'{value:.3f}', small=True)
        q.label(x0, top + 76, '0', small=True, anchor='middle')
        if gate is not None:
            gx = x0 + gate / maximum * width
            q.line(gx, top - 4, gx, top + 55, OCHRE, dash=True)
            q.label(gx, top + 76, f'门槛 {gate}', small=True, anchor='middle')
    q.label(24, 477, '实际测量时长分别为 608.527 s 与 607.436 s；温度见连续遥测图。', small=True)
    return q.finish('两轮较长验证的吞吐、P95 TTFT 与 P95 TPOT，延迟逐轮通过门槛')


def validation_temperature(root, p):
    data = rows(root, '06', 'temperature.csv')
    elapsed = [float(r['elapsed_s']) / 60 for r in data]
    temps = [float(r['temperature_c']) for r in data]
    q = Plot(p, 355, '[Spark] C=4 验证期间的连续温度', '覆盖客户端启动、预热和两轮正式测试；未推断轮次边界')
    sx, sy = q.axes(70, 92, 635, 180, (0, 21), (40, 90), [0, 5, 10, 15, 20], [40, 50, 60, 70, 80, 90])
    q.label(70, 80, 'GPU 温度 / °C', small=True)
    path = ' '.join(f'{"M" if i == 0 else "L"}{sx(x):.2f} {sy(y):.2f}' for i, (x, y) in enumerate(zip(elapsed, temps)))
    q.body.append(f'<path d="{path}" fill="none" stroke="{ACCENT}" stroke-width="1.6"/>')
    q.line(sx(0), sy(85), sx(21), sy(85), OCHRE, dash=True)
    q.label(sx(20.7), sy(85) - 8, '筛选门槛 85 °C', small=True, anchor='end')
    q.label(390, 317, '距遥测开始 / min', small=True, anchor='middle')
    q.label(24, 346, f'{len(data)} 个采样点，{min(temps):g}–{max(temps):g} °C；门槛不代表硬件保护温度。', small=True)
    return q.finish('连续温度轨迹为61到74摄氏度，低于85摄氏度示例门槛，覆盖两轮验证及其前后阶段')


PLOTS = {
    '03': {'fig-cache-measured': cache_measured},
    '04': {'fig-concurrency-results': concurrency_results, 'fig-latency-throughput': latency_throughput},
    '05': {'fig-round-spread': round_spread},
    '06': {'fig-validation-results': validation_results, 'fig-validation-temperature': validation_temperature},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--day', choices=list(PLOTS))
    args = parser.parse_args()
    out = args.root / 'site_src' / 'assets'
    out.mkdir(parents=True, exist_ok=True)
    from make_figures import check_bounds
    for day in ([args.day] if args.day else PLOTS):
        for name, render in PLOTS[day].items():
            for suffix, palette in (('light', LIGHT), ('dark', DARK)):
                result = render(args.root, palette)
                warnings = check_bounds(name, result)
                if warnings:
                    raise ValueError(f'{name}: {warnings}')
                (out / f'{name}-{suffix}.svg').write_text(result)
            print(f'{name}: light + dark')


if __name__ == '__main__':
    main()
