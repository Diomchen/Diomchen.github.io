"""Controlled CPU experiments with hypotheses, faults, sweeps and offline reports.

Run: python3 labs/workshop.py all --out labs/results/workshop-mine
Only Python standard library. Pass --seed or --tokens to change one variable.
"""
import argparse
import json
import math
from pathlib import Path
import platform
import random
from workshop_core import Decoder,attention,heads,linear,matrix,maxerr,online,quantize,rotate,softmax
from scheduler_sim import simulate

ROOT=Path(__file__).resolve().parents[1]


def result(key,title,question,verdict,rows,columns,checks,details=None,plot=None,trace=None):
    return dict(id=key,title=title,question=question,verdict=verdict,rows=rows,columns=columns,checks=checks,details=details or {},plot=plot,trace=trace or [])
def check(label,ok):
    if not ok:raise AssertionError(label)
    return {'label':label,'passed':True}


def layout(seed,tokens):
    # T=3, heads=2, d=2, identity-coded values make wrong permutations visible.
    source=[[10*t+c for c in range(4)] for t in range(3)]
    split=[heads(row,2) for row in source]
    transposed=[[split[t][h] for t in range(3)] for h in range(2)]
    flat=[x for head in transposed for row in head for x in row]
    wrong=[flat[t*4:(t+1)*4] for t in range(3)]
    correct=[[x for h in range(2) for x in transposed[h][t]] for t in range(3)]
    rows=[dict(position=t,original=source[t],correct=correct[t],wrong=wrong[t]) for t in range(3)]
    return result('layout','01 · 合头：shape 对了，元素为什么错了？','[head,token,d] 直接reshape回[token,H]，能恢复原输入吗？','先交换head/token轴，再合并相邻的head/d。目标shape相同并不代表元素对应相同。',rows,[('position','token位置'),('original','原始通道'),('correct','先转置再合头'),('wrong','直接reshape的错误结果')],[check('正确合头逐元素恢复输入',correct==source),check('错误合头必须被检测到',wrong!=source)],{'input_shape':[3,4],'split_shape':[3,2,2],'transposed_shape':[2,3,2],'transposed_values':transposed,'layout':'logical list order; not a measurement of physical torch strides'})


def cache(seed,tokens):
    rng=random.Random(seed);x=matrix(rng,tokens,8,1.);model=Decoder(seed+17)
    full,_=model.forward(x);rows=[];checks=[]
    for chunk in sorted(set([1,2,3,tokens])):
        c=None;pieces=[]
        for start in range(0,tokens,chunk):
            y,c=model.forward(x[start:start+chunk],c);pieces.extend(y)
        err=maxerr(full,pieces);checks.append(check(f'chunk={chunk} logits等价',err<1e-10))
        rows.append(dict(chunk=chunk,calls=math.ceil(tokens/chunk),error=err))
    cut=max(1,tokens//2);_,prefix=model.forward(x[:cut]);good,_=model.forward(x[cut:],prefix)
    badmask,_=model.forward(x[cut:],prefix,'mask');badpos,_=model.forward(x[cut:],prefix,'position')
    checks.extend([check('局部mask故障产生可见误差',maxerr(good,badmask)>1e-7),check('RoPE重置故障产生可见误差',maxerr(good,badpos)>1e-7)])
    trace=[]
    for i in range(tokens-cut):
        pos=cut+i;trace.append(dict(query_position=pos,past_tokens=cut,local_row=i,key_positions=list(range(tokens)),correct_mask=[int(k<=pos) for k in range(tokens)],wrong_mask=[int(k<=i) for k in range(tokens)],correct_error=maxerr(full[pos],good[i]),wrong_mask_error=maxerr(good[i],badmask[i]),wrong_position_error=maxerr(good[i],badpos[i]),reference_logits=full[pos],wrong_mask_logits=badmask[i]))
    return result('cache','02 · 完整模型缓存：找到第一个出错的token','同一组权重，full / token / chunk执行的每行logits是否相同？','两层模型的正确分块都应接近full结果。故意漏掉past偏移后，mask和RoPE分别出错；请从首个错误位置定位原因。',rows,[('chunk','chunk长度'),('calls','forward调用次数'),('error','最大logits绝对误差')],checks,{'model':'2 layers; H=8; Hq=4; Hkv=2; d=4; F=12; vocabulary=11','inputs':'fixed synthetic hidden vectors, no language quality','cache_bytes_float64':2*2*tokens*2*4*8,'negative_controls':'Only the suffix call is faulty; prefix cache stays fixed.'},dict(label='错误mask造成的logits偏差',unit='最大绝对误差',rows=[(str(t['query_position']),t['wrong_mask_error']) for t in trace]),trace)


def softmax_tiles(seed,tokens):
    rng=random.Random(seed);n=max(9,tokens);scores=[rng.gauss(0,2) for _ in range(n)];scores[-2]=12.
    values=matrix(rng,n,3,1.);weights=softmax(scores);dense=[sum(a*v[d] for a,v in zip(weights,values)) for d in range(3)];rows=[];checks=[]
    for tile in sorted(set([1,2,3,5,n])):
        actual,_=online(scores,values,tile);wrong,_=online(scores,values,tile,True)
        err=maxerr(actual,dense);checks.append(check(f'tile={tile}在线归一化等价',err<1e-11))
        rows.append(dict(tile=tile,correct_error=err,averaged_error=maxerr(wrong,dense)))
    _,trace=online(scores,values,3)
    checks.append(check('独立softmax后平均必须失败',rows[0]['averaged_error']>1e-5))
    return result('online','03 · 在线softmax：跨块的分母如何合并？','每块先softmax再平均，是否等价于整行softmax？','正确算法同步重缩放旧分母和旧加权和；独立块的平均把不同概率质量误当成同等重要。',rows,[('tile','tile长度'),('correct_error','在线合并误差'),('averaged_error','错误平均误差')],checks,{'scores':scores,'values':values,'dense_output':dense,'numerical_stability':'scores include one intentionally large value; max subtraction avoids overflow'},dict(label='错误平均随tile变化',unit='最大绝对误差',rows=[(str(r['tile']),r['averaged_error']) for r in rows]),trace)


def gqa(seed,tokens):
    rng=random.Random(seed);q=matrix(rng,8,4,1.);ks=[matrix(rng,tokens,4,1.) for _ in range(2)];vs=[matrix(rng,tokens,4,1.) for _ in range(2)]
    grouped=[attention(v,ks[h//4],vs[h//4])[0] for h,v in enumerate(q)]
    repeated_k=[ks[h//4] for h in range(8)];repeated_v=[vs[h//4] for h in range(8)]
    explicit=[attention(v,repeated_k[h],repeated_v[h])[0] for h,v in enumerate(q)]
    wrong=[attention(v,ks[h%2],vs[h%2])[0] for h,v in enumerate(q)]
    rows=[dict(head=h,group=h//4,wrong_group=h%2,correct_error=maxerr(grouped[h],explicit[h]),wrong_error=maxerr(grouped[h],wrong[h])) for h in range(8)]
    counts=[dict(kv_heads=g,kv_elements=2*tokens*g*4,qk_av_flops=4*tokens*8*4) for g in [8,4,2,1]]
    return result('gqa','04 · GQA：少存KV后，Q是否也少算？','8个Q头共用2个KV头，正确组号是 h//4 还是 h%2？','同一GQA模型的分组读取与重复KV得到相同输出。减少KV头只改变缓存轴；此处8个Q仍分别做匹配。',rows,[('head','Q头'),('group','正确KV组'),('wrong_group','错误取模组'),('correct_error','等价实现误差'),('wrong_error','错误映射偏差')],[check('分组与重复实现等价',maxerr(grouped,explicit)<1e-12),check('取模分组必须失败',maxerr(grouped,wrong)>1e-5)],{'capacity_sweep':counts,'baseline':'fixed GQA weights; not conversion of arbitrary trained MHA','repeat_note':'logical repeat example; Python references are not actual duplicated GPU allocations'},dict(label='不同KV头数的逻辑缓存',unit='元素',rows=[(str(r['kv_heads']),r['kv_elements']) for r in counts]))


def rope(seed,tokens):
    rng=random.Random(seed);q=matrix(rng,1,4,1.)[0];k=matrix(rng,1,4,1.)[0]
    product=lambda a,b:sum(x*y for x,y in zip(a,b));baseline=product(rotate(q,2),rotate(k,5));rows=[]
    for shift in [0,1,7,100,1000]:
        together=product(rotate(q,2+shift),rotate(k,5+shift));alone=product(rotate(q,2+shift),rotate(k,5))
        rows.append(dict(shift=shift,together=together,error=abs(together-baseline),q_only=alone))
    return result('rope','05 · RoPE：共同平移与只移动Q的区别','位置2和5同时加7，与只给Q位置加7，会发生什么？','共同平移保留相对角度；只改Q会改变相对距离。数学不变量不能证明长上下文的语言质量。',rows,[('shift','平移量'),('together','Q/K同移点积'),('error','对原点积误差'),('q_only','只移动Q的点积')],[check('共同平移保持点积',max(r['error'] for r in rows)<1e-10),check('只移动Q出现差异',max(abs(r['q_only']-baseline) for r in rows)>1e-4)],{'q':q,'k':k,'pairing':'half-split channel pairs (0,2), (1,3)','baseline_dot':baseline})


def quantization(seed,tokens):
    rng=random.Random(seed);w=matrix(rng,8,8,.25);w[0][0]=8.;x=matrix(rng,4,8,1.)
    # W is stored [output_channel, input_channel] here, explicitly different from linear().
    project=lambda weight:[[sum(a*b for a,b in zip(row,channel)) for channel in weight] for row in x]
    reference=project(w);rows=[];details={}
    for bits in [8,4,3,2]:
        for mode in ['tensor','row']:
            restored,q,scales=quantize(w,bits,mode=='row');actual=project(restored)
            mse=sum((a-b)**2 for aa,bb in zip(reference,actual) for a,b in zip(aa,bb))/(len(reference)*8)
            rows.append(dict(bits=bits,scale=mode,weight_error=maxerr(w,restored),output_error=maxerr(reference,actual),output_rmse=math.sqrt(mse),packed_payload_bytes=math.ceil(64*bits/8),fp32_scale_bytes=(8 if mode=='row' else 1)*4))
            if bits==4:details[mode]={'scales':scales,'integer_weights':q,'restored_weights':restored}
    bad=project(details['row']['integer_weights'])
    return result('quant','06 · 量化：相同bit数，为什么误差不同？','一个权重离群值，怎样影响per-tensor与per-output-channel的scale？','比较同bit数的两行，分开看权重误差和层输出误差。本小样本的输出RMSE不保证随bit单调变化，舍入与误差抵消会影响结果。scale有元数据成本；Python整数列表本身没有真的压成4bit。',rows,[('bits','bit'),('scale','scale粒度'),('weight_error','权重最大误差'),('output_error','层输出最大误差'),('output_rmse','层输出RMSE'),('packed_payload_bytes','理论payload字节'),('fp32_scale_bytes','scale字节')],[check('忘记反量化scale必须失败',maxerr(reference,bad)>1e-3),check('全部误差为有限数',all(math.isfinite(r['output_error']) for r in rows))],{'weights_out_in':w,'inputs':x,'four_bit_trace':details,'missing_scale_error':maxerr(reference,bad),'method':'symmetric absmax toy; not GPTQ or a quality benchmark'},dict(label='层输出RMSE：同bit比较scale粒度',unit='RMSE',rows=[(f"{r['bits']}b {r['scale']}",r['output_rmse']) for r in rows]))


def moe(seed,tokens):
    rng=random.Random(seed);xs=matrix(rng,tokens,4,1.);experts=[matrix(rng,4,4) for _ in range(4)]
    router=matrix(rng,4,4,1.);logits=[linear(x,router) for x in xs];rows=[];loads=[];checks=[];routes=[]
    for skew in [0.,4.]:
        batch_routes=[];load=[0]*4
        for t,s in enumerate(logits):
            shifted=[s[e]+(skew if e==0 else 0) for e in range(4)];selected=sorted(range(4),key=lambda e:(-shifted[e],e))[:2]
            weights=softmax([shifted[e] for e in selected]);batch_routes.append((selected,weights))
            for e in selected:load[e]+=1
        reference=[]
        for x,(selected,weights) in zip(xs,batch_routes):
            all_outputs=[linear(x,w) for w in experts]
            reference.append([sum(a*all_outputs[e][d] for e,a in zip(selected,weights)) for d in range(4)])
        routed=[[0.]*4 for _ in xs];bad=[[0.]*4 for _ in xs]
        for e in range(4):
            for t,(selected,weights) in enumerate(batch_routes):
                if e not in selected:continue
                value=linear(xs[t],experts[e]);a=weights[selected.index(e)]
                routed[t]=[v+a*y for v,y in zip(routed[t],value)];bad[t]=[v+y for v,y in zip(bad[t],value)]
        checks.extend([check(f'bias={skew}dispatch/combine等价',maxerr(reference,routed)<1e-12),check(f'bias={skew}漏gate权重必须失败',maxerr(reference,bad)>1e-6)])
        rows.append(dict(bias=skew,expert_load=load,max_to_mean=max(load)/(tokens*2/4),correct_error=maxerr(reference,routed),missing_gate_error=maxerr(reference,bad)))
        loads.append(load);routes.append([dict(token=t,selected=e,weights=a) for t,(e,a) in enumerate(batch_routes)])
    return result('moe','07 · MoE：路由、加权合并与热点专家','top-2只激活两位专家，是否意味着所有专家一样忙？','dispatch后按token身份和gate权重合并，才能恢复参考输出。仅提高专家0的路由偏好，就能观察负载变集中；这不是负载均衡算法。',rows,[('bias','专家0人为bias'),('expert_load','各专家接收token数'),('max_to_mean','最大负载/均值'),('correct_error','合并误差'),('missing_gate_error','漏乘gate误差')],checks,{'routes_by_case':routes,'expert_parameters':4*4*4,'active_expert_parameters_per_token':2*4*4,'scope':'linear toy experts, not trained SwiGLU experts; no all-to-all time'},dict(label='提高专家0偏好后的接收数量',unit='token-expert分配次数',rows=[(f'E{i}',n) for i,n in enumerate(loads[1])]))


def scheduling(seed,tokens):
    configs=[('基线',8,4,True,'mixed'),('仅关prefix',8,4,False,'mixed'),('仅减block',4,4,True,'mixed'),('仅增budget',8,8,True,'mixed'),('仅换policy',8,4,True,'prefill-first')]
    rows=[];checks=[];details={}
    for name,b,g,p,policy in configs:
        run=simulate(b,g,policy,p);summary=run['summary'];first={};finish={}
        for frame in run['trace']:
            for req in frame['requests']:
                if req['generated'] and req['name'] not in first:first[req['name']]=frame['step']
                if req['state']=='finished' and req['name'] not in finish:finish[req['name']]=frame['step']
        checks.append(check(name+'请求全部完成',summary['all_finished'] and summary['output_tokens']==16))
        rows.append(dict(case=name,blocks=b,budget=g,prefix=p,policy=policy,work=summary['input_token_work'],iterations=summary['iterations'],preemptions=summary['preemptions'],hits=summary['prefix_block_hits']))
        details[name]={'first_output_iteration':first,'finish_iteration':finish,'config':run['config'],'summary':summary}
    return result('scheduler','08 · 调度：一次只改一个变量','prefix、块数、预算、策略，分别改变哪一种工作和等待？','与基线逐行比较。输入token工作量包含重算；首输出迭代只反映这个简化模型的离散轮次，不是TTFT毫秒。',rows,[('case','对照条件'),('blocks','块数'),('budget','预算'),('work','输入token工作量'),('iterations','总迭代'),('preemptions','抢占次数'),('hits','前缀块命中')],checks,details,dict(label='固定工作负载：输入计算及重算',unit='token次',rows=[(r['case'],r['work']) for r in rows]))


LABS={'layout':layout,'cache':cache,'online':softmax_tiles,'gqa':gqa,'rope':rope,'quant':quantization,'moe':moe,'scheduler':scheduling}
def run(selected='all',seed=19,tokens=8):
    if not 4<=tokens<=32:raise ValueError('tokens must be 4..32')
    return {'schema_version':1,'kind':'computed CPU numerical experiments and explicit metadata simulations','config':{'seed':seed,'tokens':tokens,'python':platform.python_version(),'implementation':'Python standard library','gpu_measured':False},'experiments':[fn(seed,tokens) for key,fn in LABS.items() if selected in ('all',key)]}
def self_test():
    count=0
    for seed,tokens in [(19,8),(7,4),(43,13),(99,16)]:
        r=run(seed=seed,tokens=tokens)
        count+=sum(len(e['checks']) for e in r['experiments'])
    return {'scenarios':32,'contract_checks':count,'errors':[],'gpu_measured':False}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('lab',choices=['all',*LABS],default='all',nargs='?');p.add_argument('--seed',type=int,default=19);p.add_argument('--tokens',type=int,default=8);p.add_argument('--out',type=Path,default=ROOT/'labs/results/workshop');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:print(json.dumps(self_test(),ensure_ascii=False,indent=2));return
    try:report=run(a.lab,a.seed,a.tokens)
    except ValueError as e:p.error(str(e))
    from workshop_report import save
    save(report,a.out)
    print(json.dumps({'experiments':len(report['experiments']),'checks':sum(len(x['checks']) for x in report['experiments']),'report':str(a.out/'workshop-report.html'),'gpu_measured':False},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
