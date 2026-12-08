"""Export scalar benchmark results; retain prompts, errors and raw logs privately."""
import argparse
import csv
import json
import statistics
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--run-root', type=Path, required=True)
p.add_argument('--tag', action='append', required=True)
p.add_argument('--repeats', type=int, default=2)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--statistics', type=Path)
p.add_argument('--temperature-output', type=Path)
a = p.parse_args()

def read_csv(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def write_csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

def counter(path, name):
    values = [float(l.rsplit(' ', 1)[1]) for l in path.read_text().splitlines()
              if l.startswith(name+'{')]
    if not values: raise ValueError(f'Missing metric {name} in {path.name}')
    return sum(values)

rows = []
for tag in a.tag:
    folder = a.run_root/tag
    trace = read_csv(folder/'temperature.csv')
    temperatures = [float(r['temperature_c']) for r in trace]
    files = sorted(folder.glob('repeat*.json'))
    if len(files) != a.repeats: raise SystemExit(f'{tag}: expected {a.repeats} completed results')
    for file in files:
        repeat = int(file.stem.removeprefix('repeat'))
        if not file.with_suffix('.end.txt').is_file():
            raise SystemExit(f'{tag}: missing completion timestamp for {file.name}')
        d = json.loads(file.read_text())
        assert d['completed']+d['failed'] == d['num_prompts']
        inputs = d['input_lens']; outputs = [n for n in d['output_lens'] if n > 0]
        before = folder/f'repeat{repeat}.before.prom'
        after = folder/f'repeat{repeat}.after.prom'
        deltas = {key: counter(after, name)-counter(before, name) for key, name in {
            'server_completed_delta':'vllm:request_success_total',
            'server_input_tokens_delta':'vllm:request_prompt_tokens_sum',
            'server_output_tokens_delta':'vllm:request_generation_tokens_sum'}.items()}
        if d['failed'] == 0:
            assert sum(inputs) == d['total_input_tokens']
            assert sum(outputs) == d['total_output_tokens']
            assert len(outputs) == d['num_prompts']
            assert set(inputs) == {256} and set(outputs) == {128}
            assert deltas['server_completed_delta'] == d['completed']+4
            assert deltas['server_input_tokens_delta'] == deltas['server_completed_delta']*256
            assert deltas['server_output_tokens_delta'] == deltas['server_completed_delta']*128
        row = dict(run_id=f'{tag}-repeat{repeat}', concurrency=d['max_concurrency'],
            repeat=repeat, num_prompts=d['num_prompts'], completed=d['completed'], failed=d['failed'],
            input_min_tokens=min(inputs), input_max_tokens=max(inputs),
            output_min_tokens=min(outputs) if outputs else 0,
            output_max_tokens=max(outputs) if outputs else 0,
            total_input_tokens=d['total_input_tokens'], total_output_tokens=d['total_output_tokens'],
            duration_s=d['duration'], output_tok_s=d['output_throughput'], request_s=d['request_throughput'],
            mean_ttft_ms=d['mean_ttft_ms'], p95_ttft_ms=d['p95_ttft_ms'],
            mean_tpot_ms=d['mean_tpot_ms'], p95_tpot_ms=d['p95_tpot_ms'],
            p95_e2el_ms=d['p95_e2el_ms'],
            trace_temperature_min_c=min(temperatures), trace_temperature_max_c=max(temperatures),
            trace_duration_s=float(trace[-1]['elapsed_s']),
            **deltas)
        rows.append(row)
write_csv(a.output, rows)
if a.statistics:
    assert len(a.tag) == 1 and len(rows) >= 3
    data = []
    for metric, unit in [('output_tok_s','token/s'), ('duration_s','s'),
                         ('mean_ttft_ms','ms'), ('p95_ttft_ms','ms'),
                         ('mean_tpot_ms','ms'), ('p95_tpot_ms','ms'), ('p95_e2el_ms','ms')]:
        values = [float(r[metric]) for r in rows]
        mean = statistics.mean(values); sd = statistics.stdev(values)
        data.append(dict(metric=metric, n=len(values), mean=mean,
                         sample_variance=statistics.variance(values), sample_sd=sd,
                         cv_pct=100*sd/mean if mean > 0 else '', unit=unit))
    write_csv(a.statistics, data)
if a.temperature_output:
    assert len(a.tag) == 1
    write_csv(a.temperature_output, [dict(elapsed_s=r['elapsed_s'],
        temperature_c=r['temperature_c'], utilization_pct=r['utilization_pct'],
        power_w=r['power_w'] if r['power_w'] not in ['N/A','[N/A]'] else '') for r in trace])
for row in rows:
    print(row['run_id'],f"output={row['output_tok_s']:.4f} token/s",
          f"p95 TTFT={row['p95_ttft_ms']:.3f} ms",f"p95 TPOT={row['p95_tpot_ms']:.3f} ms",
          f"failed={row['failed']}")
