"""Transformer evolution: analytical costs and small algebraic controls.

Standard library only. No model downloads, GPU timing or quality claims.
"""
import argparse
import json
import math


def ledger(tokens=4096,heads=32,kv_heads=8,layers=32,head_dim=128,batch=1,element_bytes=2,hidden=768,relu_width=3072,gate_width=2048,experts=8,top_k=2):
    values=[tokens,heads,kv_heads,layers,head_dim,batch,element_bytes,hidden,relu_width,gate_width,experts,top_k]
    if any(not isinstance(x,int) or isinstance(x,bool) or x<1 for x in values):
        raise ValueError('All dimensions and counts must be positive integers')
    if heads%kv_heads or kv_heads>heads:raise ValueError('KV heads must divide query heads')
    if top_k>experts:raise ValueError('top-k cannot exceed expert count')
    unit=2*layers*batch*tokens*head_dim*element_bytes
    relu=2*hidden*relu_width;gated=3*hidden*gate_width
    pairs=tokens*(tokens+1)//2
    return {'config':dict(tokens=tokens,heads=heads,kv_heads=kv_heads,layers=layers,head_dim=head_dim,batch=batch,element_bytes=element_bytes,hidden=hidden,relu_width=relu_width,gate_width=gate_width,experts=experts,top_k=top_k),
        'kv':{'mha_bytes':unit*heads,'gqa_bytes':unit*kv_heads,'mqa_bytes':unit,'mha_to_gqa_capacity_ratio':heads/kv_heads,
            'decode_qk_av_flops':4*batch*tokens*heads*head_dim,'causal_prefill_qk_av_flops':4*batch*pairs*heads*head_dim},
        'ffn':{'relu_parameters':relu,'swiglu_parameters':gated,'swiglu_to_relu_ratio':gated/relu,'relu_matmul_flops_per_token':2*relu,'swiglu_matmul_flops_per_token':2*gated},
        'moe':{'all_expert_parameters':experts*gated,'selected_expert_parameters_per_token':top_k*gated,'selected_expert_matmul_flops_per_token':2*top_k*gated,'shared_parameters_included':False},
        'scope':'Analytical element capacity and main matmul work only; bias, elementwise operations, padding, routing, communication, framework overhead and GPU time excluded',
        'gpu_measured':False}


def dot(a,b):return sum(x*y for x,y in zip(a,b))
def mv(w,x):return [dot(r,x) for r in w]
def transpose(w):return [list(c) for c in zip(*w)]
def rotate(v,pos,theta=.17):
    a=pos*theta;c=math.cos(a);s=math.sin(a)
    return [c*v[0]-s*v[1],s*v[0]+c*v[1]]
def norm(x,rms=False):
    mean=0 if rms else sum(x)/len(x)
    centered=[v-mean for v in x];den=math.sqrt(sum(v*v for v in centered)/len(x)+1e-6)
    return [v/den for v in centered]


def experiments():
    q,k=[1.2,-.3],[.7,1.1]
    before=dot(rotate(q,2),rotate(k,5));after=dot(rotate(q,9),rotate(k,12))
    assert abs(before-after)<1e-12
    x=[1.,2.,4.];shifted=[v+10 for v in x]
    ln=max(abs(a-b) for a,b in zip(norm(x),norm(shifted)))
    rms=max(abs(a-b) for a,b in zip(norm(x,True),norm(shifted,True)))
    assert ln<1e-12 and rms>.1
    # Equivalent implementation of one GQA model, not conversion of arbitrary MHA.
    grouped_k=[[[1.,0.],[0.,1.]],[[1.,1.],[1.,-1.]]]
    grouped_v=[[[1.,2.],[2.,0.]],[[0.,1.],[3.,1.]]]
    queries=[[1.,0.],[0.,1.],[1.,1.],[-1.,1.]]
    def attn(q,ks,vs):
        scores=[dot(q,k)/math.sqrt(2) for k in ks];m=max(scores);ex=[math.exp(s-m) for s in scores];a=[e/sum(ex) for e in ex]
        return [sum(a[t]*vs[t][d] for t in range(len(vs))) for d in range(2)]
    grouped=[attn(q,grouped_k[h//2],grouped_v[h//2]) for h,q in enumerate(queries)]
    repeated_k=[grouped_k[h//2] for h in range(4)];repeated_v=[grouped_v[h//2] for h in range(4)]
    explicit=[attn(q,repeated_k[h],repeated_v[h]) for h,q in enumerate(queries)]
    assert grouped==explicit
    # MLA content-only linear identities. Positional score is a separate term.
    latent=[1.,-.5];w_k=[[1.,2.],[.5,-1.],[2.,1.]];q_c=[.2,.7,-.4]
    unfolded=dot(q_c,mv(w_k,latent));absorbed=dot(mv(transpose(w_k),q_c),latent)
    assert abs(unfolded-absorbed)<1e-12
    latents=[[1.,2.],[-1.,1.],[3.,0.]];weights=[.2,.3,.5];w_v=[[1.,2.],[-.5,1.]]
    values=[mv(w_v,c) for c in latents]
    expanded=[sum(a*v[d] for a,v in zip(weights,values)) for d in range(2)]
    pooled=[sum(a*c[d] for a,c in zip(weights,latents)) for d in range(2)]
    folded=mv(w_v,pooled);assert all(abs(a-b)<1e-12 for a,b in zip(expanded,folded))
    return {'rope':{'before':before,'shift_both_positions':after,'max_error':abs(before-after)},'norm':{'layernorm_shift_error':ln,'rmsnorm_shift_difference':rms},
        'gqa':{'grouped_equals_explicit_repeat':True,'outputs':grouped},'mla':{'content_score_error':abs(unfolded-absorbed),'value_reorder_error':max(abs(a-b) for a,b in zip(expanded,folded))},'gpu_measured':False}


def self_test():
    d=ledger();assert d['kv']['mha_bytes']==2*1024**3 and d['kv']['gqa_bytes']==512*1024**2 and d['kv']['mqa_bytes']==64*1024**2
    assert d['ffn']['relu_parameters']==d['ffn']['swiglu_parameters']==4718592
    same=ledger(gate_width=3072);assert same['ffn']['swiglu_to_relu_ratio']==1.5
    counts=0
    for heads in [4,8,32]:
        previous=None
        for groups in [g for g in range(1,heads+1) if heads%g==0]:
            current=ledger(heads=heads,kv_heads=groups)
            if previous:assert previous['kv']['decode_qk_av_flops']==current['kv']['decode_qk_av_flops']
            assert current['kv']['gqa_bytes']==current['kv']['mqa_bytes']*groups
            previous=current;counts+=1
    for kw in [{'kv_heads':3},{'top_k':9},{'tokens':0},{'element_bytes':-1}]:
        try:ledger(**kw)
        except ValueError:pass
        else:raise AssertionError(kw)
    return {'ledger_cases':counts,'negative_controls':4,'experiments':experiments(),'errors':[],'gpu_measured':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true');p.add_argument('--json',action='store_true');p.add_argument('--experiments',action='store_true')
    for name,default in [('tokens',4096),('heads',32),('kv-heads',8),('layers',32),('head-dim',128),('batch',1),('element-bytes',2),('hidden',768),('relu-width',3072),('gate-width',2048),('experts',8),('top-k',2)]:p.add_argument('--'+name,type=int,default=default)
    args=p.parse_args()
    if args.self_test:result=self_test()
    elif args.experiments:result=experiments()
    else:
        try:result=ledger(**{k:v for k,v in vars(args).items() if k not in ['self_test','json','experiments']})
        except ValueError as exc:p.error(str(exc))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
