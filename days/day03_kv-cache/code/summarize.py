"""Export cache measurements with explicit allocator and payload accounting."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--run-root', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
rows = []
for length, utilization in [(2048, 0.25), (8192, 0.25), (8192, 0.35)]:
    for repeat in [1, 2]:
        tag = f'day03-l{length}-u{utilization}-r{repeat}'
        assert (a.run_root/tag/'start.txt').is_file() and (a.run_root/tag/'end.txt').is_file()
        d = json.loads((a.run_root/tag/'cache.json').read_text())
        groups = d['groups']
        pages = {g['page_size_bytes'] for g in groups}
        assert len(pages) == 1
        page = pages.pop()
        width = max(g['layers'] for g in groups)
        assert all(g['layers'] == width for g in groups)
        full = next(g for g in groups if g['kind'] == 'FullAttentionSpec')
        mamba = next(g for g in groups if g['kind'] == 'MambaSpec')
        sizes = {'torch.bfloat16': 2, 'torch.float16': 2, 'torch.float32': 4}
        payload = sum(math.prod(s)*sizes[t] for s, t in zip(mamba['shapes'], mamba['dtypes']))
        predicted_page = 2*full['block_size']*full['num_kv_heads']*full['head_size']*sizes[full['dtype']]
        assert predicted_page == page and payload <= page
        predicted = d['num_blocks'] * width * predicted_page
        measured = d['tensor_storage_bytes']
        assert d['configured_bytes'] == predicted
        assert measured == d['after_probe_tensor_storage_bytes']
        assert d['probe_output_tokens'] == 16
        report_tokens = d['num_blocks']//len(groups)*min(g['block_size'] for g in groups)
        request_bound = 0
        for g in groups:
            if g['kind'] == 'FullAttentionSpec':
                blocks = math.ceil(length/g['block_size'])
            elif g['mamba_cache_mode'] == 'all':
                blocks = math.ceil(length/g['block_size'])
            else:
                blocks = (2 if g['mamba_cache_mode'] == 'align' else 1) + g['num_speculative_blocks']
            request_bound += blocks*g['layers']*page
        log = (a.run_root/tag/'run.log').read_text()
        logged_tokens = int(re.search(r'GPU KV cache size: ([\d,]+) tokens', log)[1].replace(',', ''))
        logged_concurrency = float(re.search(r'Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x', log)[1])
        assert logged_tokens == report_tokens
        assert abs(logged_concurrency-predicted/request_bound) <= 0.0051
        rows.append(dict(run_id=tag, repeat=repeat, max_model_len=length,
            utilization=utilization, num_blocks=d['num_blocks'], groups=len(groups),
            group_width=width, kv_heads=full['num_kv_heads'], head_dim=full['head_size'],
            dtype_bytes=sizes[full['dtype']], attention_block_tokens=full['block_size'],
            mamba_block_tokens=mamba['block_size'], page_bytes=page,
            mamba_payload_bytes_per_layer=payload,
            state_shapes=json.dumps(mamba['shapes'], separators=(',', ':')),
            state_dtypes=';'.join(mamba['dtypes']), mamba_cache_mode=mamba['mamba_cache_mode'],
            num_speculative_blocks=mamba['num_speculative_blocks'],
            logical_kv_bytes_per_token=d['logical_kv_bytes_per_token'],
            predicted_pool_bytes=predicted, measured_pool_bytes=measured,
            error_pct=100*abs(predicted-measured)/measured,
            reported_capacity_tokens=report_tokens,
            estimated_full_length_concurrency=logged_concurrency,
            request_bound_bytes=request_bound,
            after_probe_pool_bytes=d['after_probe_tensor_storage_bytes'],
            output_tokens=d['probe_output_tokens'], model_load_bytes=d['model_weight_bytes'],
            cuda_total_bytes=d['cuda_total_bytes'],
            logical_full_request_bytes=length*d['logical_kv_bytes_per_token'],
            recurrent_payload_bytes=sum(g['layers'] for g in groups if g['kind']=='MambaSpec')*payload,
            cuda_allocated_bytes=d['cuda_allocated_bytes'], cuda_reserved_bytes=d['cuda_reserved_bytes'],
            vllm_version=d['vllm'], torch_version=d['torch']))
a.output.parent.mkdir(parents=True, exist_ok=True)
with a.output.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r['run_id'], f"{r['measured_pool_bytes']/2**30:.6f} GiB", f"error={r['error_pct']:.6f}%")
