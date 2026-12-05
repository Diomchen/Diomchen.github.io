"""Reference solutions; attempt workshop_student.py before reading this file."""
import math


def absolute_mask(local_row,past,key_length):return [key<=past+local_row for key in range(key_length)]
def kv_group(query_head,query_heads,kv_heads):return query_head//(query_heads//kv_heads)
def merge_tile(old_max,old_den,old_acc,scores,values):
    new_max=max(old_max,max(scores));alpha=math.exp(old_max-new_max)
    exps=[math.exp(s-new_max) for s in scores]
    den=alpha*old_den+sum(exps)
    acc=[alpha*old_acc[d]+sum(e*v[d] for e,v in zip(exps,values)) for d in range(len(old_acc))]
    return new_max,den,acc
def combine(token_count,dimension,routes):
    out=[[0.]*dimension for _ in range(token_count)]
    for token,weight,value in routes:
        for d in range(dimension):out[token][d]+=weight*value[d]
    return out
