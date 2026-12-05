"""Explicit-backend prefill/decode sweeps. No model download.

--plan needs only stdlib. CUDA PyTorch required for actual measurements.
API contracts checked against official PyTorch v2.7.1 source, not a version pin.
Operator latency is not model throughput, TTFT or ITL.
"""
import argparse
import csv
from datetime import datetime,timezone
from html import escape as E
import json
from pathlib import Path
import statistics
import time
import warnings
from gpu_lab import diagnose

ROOT=Path(__file__).resolve().parents[1]


def cases(contexts,batches,phase='both'):
    if any(not 16<=n<=2048 for n in contexts):raise ValueError('contexts must be 16..2048')
    if any(not 1<=b<=4 for b in batches):raise ValueError('batches must be 1..4')
    result=[]
    for b in dict.fromkeys(batches):
        for n in dict.fromkeys(contexts):
            for mode in ('prefill','decode'):
                if phase not in ('both',mode):continue
                qlen=n if mode=='prefill' else 1
                result.append(dict(phase=mode,batch=b,context=n,q_shape=[b,8,qlen,64],kv_shape=[b,8,n,64],output_shape=[b,8,qlen,64],is_causal=mode=='prefill',qkv_bf16_bytes=b*8*(qlen+2*n)*64*2,visible_qk_pairs=b*8*(n*(n+1)//2 if mode=='prefill' else n),dense_scores_fp32_bytes=b*8*qlen*n*4))
    return result


def measure(torch,fn,repeats):
    for _ in range(5):fn()
    torch.cuda.synchronize()
    base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    samples=[];wall_samples=[]
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        torch.cuda.synchronize();wall=time.perf_counter();start.record()
        for _ in range(repeats):fn()
        end.record();end.synchronize()
        wall_samples.append((time.perf_counter()-wall)*1000/repeats)
        samples.append(start.elapsed_time(end)/repeats)
    return dict(cuda_ms_median=statistics.median(samples),cuda_ms_min=min(samples),cuda_ms_max=max(samples),cuda_ms_samples=samples,wall_ms_median=statistics.median(wall_samples),wall_ms_samples=wall_samples,peak_extra_bytes=torch.cuda.max_memory_allocated()-base,baseline_allocated_bytes=base,repeats=repeats,groups=5,warmup=5)


def run_case(torch,F,sdpa_kernel,SDPBackend,c,repeats,seed):
    torch.cuda.empty_cache();torch.manual_seed(seed)
    q=torch.randn(c['q_shape'],device='cuda',dtype=torch.bfloat16)
    k=torch.randn(c['kv_shape'],device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k)
    # Reference uses explicit absolute positions, independently of is_causal.
    qlen=c['q_shape'][2];n=c['context']
    qpos=torch.arange(n-qlen,n,device='cuda')
    visible=torch.arange(n,device='cuda')[None,:]<=qpos[:,None]
    with sdpa_kernel(SDPBackend.MATH):
        reference=F.scaled_dot_product_attention(q.float(),k.float(),v.float(),attn_mask=visible,dropout_p=0.,is_causal=False)
    del visible,qpos
    rows=[]
    for name,backend in [('math',SDPBackend.MATH),('flash',SDPBackend.FLASH_ATTENTION)]:
        row=dict(c,backend=name,dtype='bfloat16',status='pending',atol=.03,rtol=.03)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                with sdpa_kernel(backend):
                    def fn():return F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=c['is_causal'])
                    candidate=fn();row['max_abs_error']=(candidate.float()-reference).abs().max().item()
                    torch.testing.assert_close(candidate.float(),reference,atol=row['atol'],rtol=row['rtol'])
                    del candidate
                    row.update(measure(torch,fn,repeats));row['status']='measured'
            except torch.cuda.OutOfMemoryError as exc:
                row.update(status='failed',reason='CUDA out of memory: '+str(exc))
            except AssertionError as exc:
                row.update(status='failed',reason='Correctness failed; no timing: '+str(exc))
            except RuntimeError as exc:
                unsupported=any(s in str(exc).lower() for s in ['no available kernel','no viable backend','not compiled with flash','does not support'])
                row.update(status='skipped' if name=='flash' and unsupported else 'failed',reason=str(exc))
            row['warnings']=list(dict.fromkeys(str(w.message) for w in caught))
        rows.append(row)
        # Do not retain a failed candidate while measuring the next backend.
        candidate=None
    return rows


def save(report,directory):
    from workshop_report import table,bars
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'gpu-workshop.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    rows=report['results'];columns=[('phase','阶段'),('context','T'),('batch','B'),('backend','后端'),('status','状态'),('max_abs_error','最大绝对误差'),('cuda_ms_median','CUDA中位ms'),('cuda_ms_min','最小ms'),('cuda_ms_max','最大ms'),('peak_extra_bytes','额外分配byte')]
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (directory/'gpu-workshop.csv').open('w',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    css='\n'.join((ROOT/'assets'/f).read_text(encoding='utf-8') for f in ['course.css','deep-dive.css','workshop.css'])
    body='<h1>本次GPU算子测量</h1><p>只在status=measured的行读取耗时。failed或skipped不是0ms。固定QKV的attention实验，不是整网吞吐或TTFT。</p><p>同一shape/phase内比较math与flash；BF16输入对FP32数学参考先校验，再warmup 5次、测5组。表中min/max是组均值的范围，不是置信区间。额外分配是PyTorch allocator峰值相对基线的增量。</p><p><a href="gpu-workshop.json">JSON全部采样</a> · <a href="gpu-workshop.csv">CSV</a></p>'
    body+=table({'columns':columns,'rows':rows})
    for mode in ('prefill','decode'):
        values=[(f"B{r['batch']} T{r['context']} {r['backend']}",r['cuda_ms_median']) for r in rows if r['phase']==mode and r['status']=='measured']
        if values:body+=bars({'label':mode+'：每调用CUDA中位数','unit':'ms','rows':values})
    body+='<h2>环境与完整采样</h2><pre>'+E(json.dumps(report,ensure_ascii=False,indent=2))+'</pre>'
    page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GPU算子测量</title><style>'+css+'</style></head><body><main class="page workshop-page">'+body+'</main></body></html>'
    (directory/'gpu-workshop.html').write_text(page,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',action='store_true');parser.add_argument('--diagnose',action='store_true')
    parser.add_argument('--contexts',type=int,nargs='+',default=[128,512,1024]);parser.add_argument('--batches',type=int,nargs='+',default=[1])
    parser.add_argument('--phase',choices=['prefill','decode','both'],default='both');parser.add_argument('--repeats',type=int,default=20)
    parser.add_argument('--seed',type=int,default=19);parser.add_argument('--out',type=Path,default=ROOT/'labs/results/gpu-workshop');args=parser.parse_args()
    try:plan=cases(args.contexts,args.batches,args.phase)
    except ValueError as exc:parser.error(str(exc))
    if not 1<=args.repeats<=100:parser.error('repeats must be 1..100')
    if args.plan:
        print(json.dumps({'kind':'shape and theoretical payload plan only; no GPU measurements','decode_mask':'Q is at absolute T-1; all T keys including current token visible; is_causal=False','cases':plan},ensure_ascii=False,indent=2));return
    info=diagnose();print(json.dumps(info,ensure_ascii=False,indent=2))
    if args.diagnose:return
    if not info.get('torch_installed'):parser.exit(2,'PyTorch missing. Activate your WSL CUDA environment or set LAB_PYTHON. --plan works without torch. Nothing was installed.\n')
    if not info.get('cuda_available'):parser.exit(2,'CUDA unavailable in this interpreter; check the PyTorch CUDA build and nvidia-smi.\n')
    import torch
    import torch.nn.functional as F
    try:from torch.nn.attention import sdpa_kernel,SDPBackend
    except ImportError:parser.exit(2,'This PyTorch does not expose torch.nn.attention.sdpa_kernel. Use a compatible environment.\n')
    if not torch.cuda.is_bf16_supported():parser.exit(2,'This preset requires CUDA BF16 support.\n')
    free,_=torch.cuda.mem_get_info()
    if free<2*1024**3:parser.exit(2,'This small preset needs at least 2 GiB free CUDA memory.\n')
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest');rows=[]
    with torch.inference_mode():
        for c in plan:
            try:rows.extend(run_case(torch,F,sdpa_kernel,SDPBackend,c,args.repeats,args.seed))
            except RuntimeError as exc:rows.append(dict(c,backend='fp32-reference',status='failed',reason=str(exc)))
    report={'time_utc':datetime.now(timezone.utc).isoformat(),'environment':info,'configuration':vars(args)|{'out':str(args.out)},'results':rows,'scope':'synthetic attention operator only; no language model or framework measured'}
    save(report,args.out);print('Saved:',args.out/'gpu-workshop.html')
    if any(row['status']=='failed' for row in rows):raise SystemExit(1)


if __name__=='__main__':main()
