"""Lesson 04's paged KV example. Standard library only; no GPU or timing claims."""
import argparse
import json
import math

K=[[1,0],[0,1],[1,1],[1,-1]]
V=[[1,0],[0,2],[2,1],[1,3]]
Q=[[1,0],[0,1],[1,1],[1,0]]
STARTS={'decode':3,'prefill':0,'prefix':2}


def store(cache,slot,key,value):
    """Model the kernel's -1 guard; -1 must never index the last cache row."""
    if slot==-1:
        return
    if not 0<=slot<len(cache):
        raise ValueError('Invalid cache slot')
    cache[slot]=(list(key),list(value))


def attention(q,keys,values,query):
    scores=[sum(x*y for x,y in zip(q,k))/math.sqrt(2) if t<=query else -math.inf for t,k in enumerate(keys)]
    peak=max(scores)
    exps=[math.exp(x-peak) for x in scores]
    weights=[x/sum(exps) for x in exps]
    output=[sum(a*v[d] for a,v in zip(weights,values)) for d in range(2)]
    return scores,weights,output


def run(mode='decode',query=3,relocate=False):
    start=STARTS[mode]
    if not start<=query<=3:
        raise ValueError('Query must belong to this round\'s new input positions')
    table=[1,4] if relocate else [3,0]
    slots=[table[t//2]*2+t%2 for t in range(4)]
    positions=list(range(start,4));cache=[None]*10
    for t in range(start):
        store(cache,slots[t],K[t],V[t])
    before=list(cache)
    for t in positions:
        store(cache,slots[t],K[t],V[t])
    if mode=='prefill':
        keys,values=K,V
        path='packed input K/V directly (cache was also written for later rounds)'
    else:
        keys,values=zip(*(cache[slots[t]] for t in range(4)))
        path='paged cache in logical time order'
    scores,weights,output=attention(Q[query],keys,values,query)
    return {'mode':mode,'query':query,'positions':positions,'input_row':query-start,
            'block_table':table,'slot_mapping':[slots[t] for t in positions],
            'logical_slots':slots,'read_path':path,'read_slots':slots[:query+1] if mode!='prefill' else None,
            'q':Q[query],'scores':scores,'weights':weights,'output':output,
            'cache_before':before,'cache_after':cache,'gpu_measured':False}


def self_test():
    cases=0
    for mode,start in STARTS.items():
        for query in range(start,4):
            base=run(mode,query);moved=run(mode,query,True)
            expected=attention(Q[query],K,V,query)[2]
            assert base['output']==expected==moved['output']
            assert base['logical_slots']==[6,7,0,1]
            assert moved['logical_slots']==[2,3,8,9]
            assert base['slot_mapping']==[6,7,0,1][start:]
            assert abs(sum(base['weights'])-1)<1e-12
            assert all(a==0 for a in base['weights'][query+1:])
            assert all(base['cache_before'][base['logical_slots'][t]]==base['cache_after'][base['logical_slots'][t]] for t in range(start))
            cases+=1
    # Negative control: make the just-written value stale. Attention must change.
    stale=[v[:] for v in V];stale[3]=[0,0]
    assert attention(Q[3],K,stale,3)[2]!=run()['output']
    # A masked future value cannot change an earlier query's output.
    future=[v[:] for v in V];future[3]=[10000,10000]
    assert attention(Q[1],K,future,1)[2]==run('prefill',1)['output']
    # Sentinel must be checked before indexing a Python list or GPU pointer.
    cache=[None]*10;store(cache,-1,[99,99],[99,99]);assert cache==[None]*10
    return {'scenario_query_cases':cases,'groups':['paged equals contiguous','physical relocation invariant','new writes preserve history','causal mask with future-value negative control','stale current V changes result','minus-one sentinel skips writing'],'gpu_measured':False,'errors':[]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=STARTS,default='decode');p.add_argument('--query',type=int,default=3)
    p.add_argument('--relocate',action='store_true');p.add_argument('--json',action='store_true');p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        print(json.dumps(self_test(),ensure_ascii=False,indent=2));return
    try:r=run(a.mode,a.query,a.relocate)
    except ValueError as e:p.error(str(e))
    if a.json:
        # JSON has no infinity literal. A masked score is represented as null.
        r['scores']=[x if math.isfinite(x) else None for x in r['scores']]
        print(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False));return
    for field in ['mode','query','input_row','positions','block_table','slot_mapping','logical_slots','read_path','read_slots','q','scores','weights','output','gpu_measured']:
        print(f'{field}: {r[field]}')


if __name__=='__main__':main()
