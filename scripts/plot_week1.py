"""Render Week 1 figures from cleaned, measured CSV files."""
import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path.cwd())
parser.add_argument('--day', choices=['04', '06'], required=True)
args = parser.parse_args()
root = args.root.resolve()
sys.path.insert(0, str(root / 'common'))
from plotstyle import apply, NV
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

apply()

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

if args.day == '04':
    groups = defaultdict(list)
    day04 = root / 'days/day04_continuous-batching'
    for row in rows(day04 / 'results/results.csv'):
        groups[int(row['concurrency'])].append(row)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    for ax, metric, label, limit in zip(
        axes, ['p95_ttft_ms', 'p95_tpot_ms'], ['P95 TTFT / ms', 'P95 TPOT / ms'], [1000, 80]
    ):
        points = []
        all_x, all_y = [], []
        for concurrency, samples in sorted(groups.items()):
            x = [float(r[metric]) for r in samples]
            y = [float(r['output_tok_s']) for r in samples]
            all_x.extend(x); all_y.extend(y)
            ax.scatter(x, y, color=NV['gray'], alpha=0.45, s=20, zorder=1,
                       label='Individual runs' if not points else None)
            mx, my = statistics.mean(x), statistics.mean(y)
            points.append((mx, my, concurrency))
            ax.errorbar(mx, my, xerr=[[mx-min(x)], [max(x)-mx]],
                        yerr=[[my-min(y)], [max(y)-my]], fmt='o', color=NV['dark'],
                        ecolor=NV['gray'], capsize=3, markersize=5)
            ax.annotate(f'C={concurrency}', (mx, my), xytext=(7, 7),
                        textcoords='offset points', fontsize=10)
        frontier = sorted((x, y, c) for x, y, c in points if not any(
            x2 <= x and y2 >= y and (x2 < x or y2 > y) for x2, y2, _ in points))
        ax.plot([p[0] for p in frontier], [p[1] for p in frontier],
                color=NV['green'], label='Pareto frontier of run means', zorder=0)
        ax.axvline(limit, color=NV['blue'], linestyle='--', linewidth=1.2,
                   label=f'Selection threshold: {limit} ms')
        ax.set(xlabel=label, ylabel='Output throughput / token/s',
               xlim=(0, max(limit * 1.1, max(all_x)*1.15)),
               ylim=(0, max(all_y)*1.25))
        ax.legend(loc='lower right', fontsize=8)
    fig.suptitle('DGX Spark · Qwen3.5-9B · ranges across two runs', fontsize=13)
    fig.savefig(day04 / 'results/pareto.png')
    plt.close(fig)


if args.day == '06':
    day06 = root / 'days/day06_operating-point'
    trace = rows(day06 / 'results/temperature.csv')
    validation = rows(day06 / 'results/results.csv')
    concurrency = int(validation[0]['concurrency'])
    fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
    ax.plot([float(r['elapsed_s'])/60 for r in trace],
            [float(r['temperature_c']) for r in trace], color=NV['green'])
    ax.axhline(85, color=NV['blue'], linestyle='--', linewidth=1.2,
               label='Selection threshold: 85 °C')
    ax.set(xlabel='Elapsed time / min', ylabel='GPU temperature / °C', ylim=(0, 90),
           title=f'DGX Spark · Qwen3.5-9B · C={concurrency} · two validation runs')
    ax.legend(loc='lower right')
    fig.savefig(day06 / 'results/temperature.png')
    plt.close(fig)
