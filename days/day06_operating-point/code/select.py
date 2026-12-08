"""Select among measured configurations using predefined latency thresholds."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('results', type=Path)
p.add_argument('--validation-prompts', action='store_true')
a = p.parse_args()
groups = defaultdict(list)
with a.results.open(newline='') as f:
    for row in csv.DictReader(f): groups[int(row['concurrency'])].append(row)
passing = []
for concurrency, rows in groups.items():
    if len(rows) < 2: raise SystemExit(f'Need two repeats at concurrency {concurrency}')
    good = all(int(r['failed']) == 0 and float(r['p95_ttft_ms']) <= 1000
               and float(r['p95_tpot_ms']) <= 80
               and float(r['trace_temperature_max_c']) < 85 for r in rows)
    if good:
        passing.append((statistics.mean(float(r['output_tok_s']) for r in rows), concurrency))
if not passing: raise SystemExit('No measured configuration passes the predefined criteria')
throughput, concurrency = max(passing)
if a.validation_prompts:
    print(max(64, math.ceil(600*throughput/128/concurrency)*concurrency))
else:
    print(concurrency)
