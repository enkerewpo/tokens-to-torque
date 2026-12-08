"""Compare model KV arithmetic with actual vLLM cache tensor storage."""
import argparse
import json
from pathlib import Path

class CacheInspector:
    def cache_snapshot(self):
        import torch
        runner = self.model_runner
        cfg = runner.kv_cache_config
        stores = {}
        def visit(obj):
            if isinstance(obj, torch.Tensor):
                s = obj.untyped_storage()
                stores[s.data_ptr()] = s.nbytes()
            elif isinstance(obj, dict):
                for x in obj.values(): visit(x)
            elif isinstance(obj, (list, tuple)):
                for x in obj: visit(x)
        visit(runner.kv_caches)
        groups = []
        for g in cfg.kv_cache_groups:
            spec = g.kv_cache_spec
            groups.append(dict(kind=type(spec).__name__, layers=len(g.layer_names),
                               spec=repr(spec), block_size=spec.block_size,
                               page_size_bytes=spec.page_size_bytes,
                               shapes=getattr(spec, 'shapes', None),
                               dtypes=[str(t) for t in getattr(spec, 'dtypes', ())],
                               num_kv_heads=getattr(spec, 'num_kv_heads', None),
                               head_size=getattr(spec, 'head_size', None),
                               dtype=str(getattr(spec, 'dtype', None)),
                               page_size_padded=getattr(spec, 'page_size_padded', None),
                               mamba_cache_mode=getattr(spec, 'mamba_cache_mode', None),
                               num_speculative_blocks=getattr(spec, 'num_speculative_blocks', 0)))
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return dict(num_blocks=cfg.num_blocks, groups=groups,
                    cuda_free_bytes=free_bytes, cuda_total_bytes=total_bytes,
                    model_weight_bytes=getattr(runner, 'model_memory_usage', None),
                    configured_bytes=sum(t.size for t in cfg.kv_cache_tensors),
                    tensor_storage_bytes=sum(stores.values()), storages=len(stores),
                    cuda_allocated_bytes=torch.cuda.memory_allocated(),
                    cuda_reserved_bytes=torch.cuda.memory_reserved())

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--max-model-len', type=int, required=True)
    p.add_argument('--gpu-memory-utilization', type=float, required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    from vllm import LLM, SamplingParams
    import vllm, torch
    llm = LLM(model=a.model, dtype='bfloat16', max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_memory_utilization,
              max_num_seqs=64, max_num_batched_tokens=2048,
              enforce_eager=True, enable_prefix_caching=False,
              limit_mm_per_prompt={'image': 0, 'video': 0}, seed=42,
              worker_extension_cls='cache_probe.CacheInspector')
    result = llm.collective_rpc('cache_snapshot')[0]
    result.update(max_model_len=a.max_model_len, utilization=a.gpu_memory_utilization,
                  vllm=vllm.__version__, torch=torch.__version__)
    config = json.loads((Path(a.model)/'config.json').read_text())['text_config']
    result['logical_kv_bytes_per_token'] = (config['layer_types'].count('full_attention') *
        config['num_key_value_heads'] * config['head_dim'] * 2 * 2)
    result['probe_output_tokens'] = len(llm.generate(['Explain KV cache briefly.'],
        SamplingParams(temperature=0, max_tokens=16, ignore_eos=True))[0].outputs[0].token_ids)
    result['after_probe_tensor_storage_bytes'] = llm.collective_rpc('cache_snapshot')[0]['tensor_storage_bytes']
    assert result['tensor_storage_bytes'] > 0
    assert result['probe_output_tokens'] == 16
    Path(a.output).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    llm.llm_engine.engine_core.shutdown()
