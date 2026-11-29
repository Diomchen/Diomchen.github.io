"""Analytical Transformer ledger. Standard library only; never a GPU benchmark.

python3 labs/cost_lab.py --self-test
python3 labs/cost_lab.py --model qwen --tokens 4096 --json
python3 labs/cost_lab.py --mode decode --context 4096 --batch 8
"""
from dataclasses import dataclass, asdict
import argparse
import json


@dataclass(frozen=True)
class Model:
    hidden: int
    q_heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    layers: int
    vocab: int
    gated: bool = True


MODELS = {
    'qwen': Model(1024, 16, 8, 128, 3072, 28, 151936),
    'toy': Model(4, 2, 2, 2, 8, 1, 8, False),
}


def ledger(model, batch=1, tokens=1024, context=1024, mode='prefill',
           causal=False, size=2, all_logits=False):
    """Dominant matmul FLOPs; no norm, softmax, RoPE or launch cost.

    context includes the current query token in decode. Full-square prefill is
    a counting baseline, not an assertion about any backend's executed tiles.
    causal=True counts ideal visible pairs; actual tiled work can be higher.
    Weight bytes count matrix parameters once, assuming tied embedding/head.
    """
    if min(batch, tokens, context, size) < 1 or mode not in ('prefill', 'decode'):
        raise ValueError('Positive dimensions and prefill/decode mode required')
    h, q, k, f = model.hidden, model.q_heads*model.head_dim, model.kv_heads*model.head_dim, model.ffn
    n = batch*tokens if mode == 'prefill' else batch
    pairs = batch*(tokens*(tokens+1)//2 if causal else tokens*tokens) if mode == 'prefill' else batch*context
    rows = n if all_logits else batch
    stages = {
        'qkv': 2*n*h*(q+2*k)*model.layers,
        'qk': 2*pairs*q*model.layers,
        'av': 2*pairs*q*model.layers,
        'output': 2*n*q*h*model.layers,
        'ffn': (6 if model.gated else 4)*n*h*f*model.layers,
        'lm_head': 2*rows*h*model.vocab,
    }
    layer_params = h*(q+2*k)+q*h+(3 if model.gated else 2)*h*f
    weight_bytes = (model.layers*layer_params+h*model.vocab)*size
    length = tokens if mode == 'prefill' else context
    kv_bytes = 2*model.layers*batch*length*k*size
    # Capacity of ONE dense score tensor. Masking alone does not halve it.
    score_bytes = batch*model.q_heads*(tokens*tokens if mode == 'prefill' else context)*size
    # Simplified streaming proxy: weights once per step + KV once per request.
    # This is NOT a backend-specific traffic count or a VRAM peak estimate.
    traffic_proxy = weight_bytes + (kv_bytes if mode == 'decode' else 0)
    return dict(model=asdict(model), mode=mode, batch=batch, tokens=tokens,
                context=length, causal_pairs=causal, logits_rows=rows,
                flops=stages, total_flops=sum(stages.values()),
                matrix_weight_bytes=weight_bytes, kv_capacity_bytes=kv_bytes,
                one_score_tensor_bytes=score_bytes,
                streaming_proxy_bytes=traffic_proxy,
                proxy_flops_per_byte=sum(stages.values())/traffic_proxy)


def self_test():
    # Independent tiny loops count multiply/add slots of one actual GEMM.
    count = sum(2 for _i in range(3) for _j in range(12) for _k in range(4))
    toy = ledger(MODELS['toy'], tokens=3)
    assert count == toy['flops']['qkv'] == 288
    assert toy['total_flops'] == 976
    pairs = sum(1 for i in range(4) for j in range(4) if j <= i)
    tri = ledger(MODELS['toy'], tokens=4, causal=True)
    assert tri['flops']['qk'] == 2*pairs*4 == 80
    a, b = (ledger(MODELS['qwen'], tokens=t) for t in (1024, 2048))
    assert b['flops']['qk'] == 4*a['flops']['qk']
    assert b['flops']['ffn'] == 2*a['flops']['ffn']
    assert b['one_score_tensor_bytes'] == 4*a['one_score_tensor_bytes']
    assert a['matrix_weight_bytes'] == b['matrix_weight_bytes']
    d1, d8 = (ledger(MODELS['qwen'], mode='decode', context=4096, batch=b) for b in (1, 8))
    assert d8['matrix_weight_bytes'] == d1['matrix_weight_bytes']
    assert d8['kv_capacity_bytes'] == 8*d1['kv_capacity_bytes']
    assert d1['kv_capacity_bytes'] == 448*1024**2
    assert d1['matrix_weight_bytes'] == 1191968768
    # GQA cuts K/V width; queries still issue the same number of score dots.
    mha = Model(1024, 16, 16, 128, 3072, 28, 151936)
    m = ledger(mha, mode='decode', context=4096)
    assert m['kv_capacity_bytes'] == 2*d1['kv_capacity_bytes']
    assert m['flops']['qk'] == d1['flops']['qk']
    # Total cached attention across G new forwards: arithmetic series, not G*S.
    p, g = 5, 4
    assert sum(p+i for i in range(1, g+1)) == g*p+g*(g+1)//2 == 30
    return ['tiny GEMM and whole ledger', 'causal visible pairs', 'T scaling',
            'batch reuse and KV capacity', 'GQA query work', 'generation sum']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, default='qwen')
    p.add_argument('--tokens', type=int, default=1024)
    p.add_argument('--context', type=int, default=4096)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--mode', choices=['prefill', 'decode'], default='prefill')
    p.add_argument('--causal', action='store_true')
    p.add_argument('--all-logits', action='store_true')
    p.add_argument('--json', action='store_true')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        print(json.dumps({'analytical_checks':self_test(), 'gpu_measured':False}, indent=2))
        return
    try:
        x = ledger(MODELS[args.model], args.batch, args.tokens, args.context,
                   args.mode, args.causal, all_logits=args.all_logits)
    except ValueError as e:
        p.error(str(e))
    if args.json:
        print(json.dumps(x, indent=2)); return
    print('ANALYTICAL ESTIMATE ONLY; NOT MEASURED GPU PERFORMANCE')
    print(args.model, args.mode, 'batch=', args.batch, 'context=', x['context'])
    for name, f in x['flops'].items(): print(f'{name:12s} {f/1e9:10.6f} GFLOPs')
    for name in ['matrix_weight_bytes','kv_capacity_bytes','one_score_tensor_bytes']:
        print(f'{name:24s} {x[name]/1024**2:10.3f} MiB')
    print('Omitted: elementwise ops, allocation, workspaces, fragmentation, traffic details, host and launch time.')


if __name__ == '__main__':
    main()
