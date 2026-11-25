# 章节ID: 27_mst
# 依赖: Python 3标准库；不需要第三方库
# 运行: python3 examples/27_mst.py
"""合成K4；Kruskal并用全部三边组合核对全局最优。"""
from itertools import combinations
import json
NODES=['A','B','C','D']
EDGES=[('A','B',1),('B','C',2),('A','C',3),('B','D',4),('C','D',5),('A','D',6)]

def tree_weight(subset):
    parent={v:v for v in NODES}
    def root(v):
        while parent[v]!=v:
            parent[v]=parent[parent[v]]; v=parent[v]
        return v
    for u,v,w in subset:
        ru,rv=root(u),root(v)
        if ru==rv: return None
        parent[ru]=rv
    if len(subset)!=len(NODES)-1 or len({root(v) for v in NODES})!=1: return None
    return sum(w for u,v,w in subset)

parent={v:v for v in NODES}
def root(v):
    if parent[v]!=v: parent[v]=root(parent[v])
    return parent[v]
chosen=[]; trace=[]
for u,v,w in sorted(EDGES,key=lambda e:e[2]):
    ru,rv=root(u),root(v)
    accept=ru!=rv
    trace.append({'edge':[u,v,w],'accepted':accept})
    if accept:
        parent[ru]=rv; chosen.append((u,v,w))
    if len(chosen)==len(NODES)-1: break
valid=[(tree_weight(c),c) for c in combinations(EDGES,3) if tree_weight(c) is not None]
best=min(w for w,c in valid)
assert chosen==[('A','B',1),('B','C',2),('B','D',4)]
assert tree_weight(chosen)==best==7
assert len(valid)==16
assert sum(w==best for w,c in valid)==1
# MST上C-B-D长6，原图直接C-D长5，故并非全对最短路。
assert 2+4>5
# 负边不影响MST定义：AB由1改-1，最优权重由7改5。
negative_edges=[(u,v,-1 if (u,v)==('A','B') else w) for u,v,w in EDGES]
negative_best=min(w for c in combinations(negative_edges,3) if (w:=tree_weight(c)) is not None)
assert negative_best==5
print(json.dumps({'edges':EDGES,'selection_trace':trace,'mst_edges':chosen,'total_weight':7,'edge_count':len(chosen),'connected':True,'enumerated_combinations':20,'valid_spanning_trees':len(valid),'enumerated_minimum':best,'optimal_tree_count':sum(w==best for w,c in valid),'tree_C_to_D':6,'original_direct_C_to_D':5,'negative_edge_case_optimum':negative_best},sort_keys=True))
