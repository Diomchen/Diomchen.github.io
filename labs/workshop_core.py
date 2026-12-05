"""Small float64-like Python computations for controlled teaching experiments.

No GPU, model download, training quality or framework throughput claims.
Row-vector matrices use [in, out]; cache is [token, kv_head, channel].
"""
import math
import random


def dot(a,b):return sum(x*y for x,y in zip(a,b))
def linear(x,w):return [sum(x[i]*w[i][j] for i in range(len(x))) for j in range(len(w[0]))]
def add(a,b):return [x+y for x,y in zip(a,b)]
def maxerr(a,b):
    if isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise ValueError('Cannot compare different shapes')
        return max((maxerr(x,y) for x,y in zip(a,b)),default=0.)
    error=abs(a-b)
    return error if math.isfinite(error) else math.inf
def rms(x):
    scale=math.sqrt(sum(v*v for v in x)/len(x)+1e-6)
    return [v/scale for v in x]
def softmax(scores):
    m=max(scores);ex=[math.exp(x-m) for x in scores];total=sum(ex)
    return [x/total for x in ex]
def attention(q,k,v,allowed=None):
    scores=[dot(q,row)/math.sqrt(len(q)) for row in k]
    if allowed is not None:scores=[s if ok else -math.inf for s,ok in zip(scores,allowed)]
    weights=softmax(scores)
    return [sum(a*row[d] for a,row in zip(weights,v)) for d in range(len(v[0]))],weights
def rotate(x,pos,base=10000.):
    half=len(x)//2;out=[0.]*len(x)
    for i in range(half):
        theta=pos*base**(-2*i/len(x));c=math.cos(theta);s=math.sin(theta)
        out[i]=x[i]*c-x[i+half]*s;out[i+half]=x[i]*s+x[i+half]*c
    return out
def heads(x,n):
    d=len(x)//n;return [x[h*d:(h+1)*d] for h in range(n)]
def matrix(rng,a,b,scale=.18):return [[rng.gauss(0,scale) for _ in range(b)] for _ in range(a)]


class Decoder:
    """Random two-layer H8, Q4/KV2, d4, F12, vocabulary11 decoder.

    Pre-RMSNorm, head Q/K RMSNorm, RoPE, GQA, residual, SwiGLU, final norm.
    This is executable math; no tokenizer, training, dropout, or GPU kernel.
    """
    def __init__(self,seed=19):
        rng=random.Random(seed);self.weights=[];self.hq=4;self.hkv=2;self.d=4
        for _ in range(2):
            self.weights.append({k:matrix(rng,a,b) for k,a,b in [('q',8,16),('k',8,8),('v',8,8),('o',16,8),('g',8,12),('u',8,12),('down',12,8)]})
        self.lm=matrix(rng,8,11)
    def forward(self,x,cache=None,fault=None):
        cache=cache if cache is not None else [([],[]),([],[])];next_cache=[]
        for w,(oldk,oldv) in zip(self.weights,cache):
            past=len(oldk);qs=[];newk=[];newv=[]
            for i,row in enumerate(x):
                z=rms(row);pos=i if fault=='position' else past+i
                qs.append([rotate(rms(h),pos) for h in heads(linear(z,w['q']),4)])
                newk.append([rotate(rms(h),pos) for h in heads(linear(z,w['k']),2)])
                newv.append(heads(linear(z,w['v']),2))
            ks=oldk+newk;vs=oldv+newv;next_cache.append((ks,vs));out=[]
            for i,(row,qheads) in enumerate(zip(x,qs)):
                context=[];end=i if fault=='mask' else past+i
                for h,q in enumerate(qheads):
                    group=h//2
                    value,_=attention(q,[k[group] for k in ks],[v[group] for v in vs],[t<=end for t in range(len(ks))])
                    context.extend(value)
                residual=add(row,linear(context,w['o']));z=rms(residual)
                gate=linear(z,w['g']);up=linear(z,w['u'])
                activated=[g/(1+math.exp(-g))*u for g,u in zip(gate,up)]
                out.append(add(residual,linear(activated,w['down'])))
            x=out
        return [linear(rms(row),self.lm) for row in x],next_cache


def online(scores,values,tile,wrong=False):
    m=-math.inf;den=0.;acc=[0.]*len(values[0]);trace=[];partial=[]
    for start in range(0,len(scores),tile):
        ss=scores[start:start+tile];vv=values[start:start+tile];mb=max(ss)
        e=[math.exp(s-mb) for s in ss];lb=sum(e)
        ob=[sum(a*v[d] for a,v in zip(e,vv)) for d in range(len(acc))]
        newm=max(m,mb);alpha=math.exp(m-newm);beta=math.exp(mb-newm)
        previous={'old_max':m if math.isfinite(m) else None,'old_denominator':den,'old_accumulator':acc[:],'tile_scores':ss,'tile_max':mb,'tile_denominator':lb,'tile_accumulator':ob}
        den=alpha*den+beta*lb;acc=[alpha*a+beta*b for a,b in zip(acc,ob)];m=newm
        partial.append([a/lb for a in ob])
        trace.append({**previous,'tile_start':start,'tile_end_exclusive':start+len(ss),'new_max':m,'old_rescale':alpha,'tile_rescale':beta,'denominator':den,'accumulator':acc[:],'output_so_far':[a/den for a in acc]})
    return ([sum(p[d] for p in partial)/len(partial) for d in range(len(acc))] if wrong else [a/den for a in acc]),trace


def quantize(w,bits,per_row):
    """Symmetric absmax round-to-nearest toy quantization, not GPTQ/AWQ."""
    limit=2**(bits-1)-1;global_scale=max(abs(x) for row in w for x in row)/limit
    scales=[max(abs(x) for x in row)/limit for row in w] if per_row else [global_scale]*len(w)
    integers=[];restored=[]
    for row,scale in zip(w,scales):
        scale=scale or 1.;q=[max(-limit,min(limit,round(x/scale))) for x in row]
        integers.append(q);restored.append([i*scale for i in q])
    return restored,integers,scales
