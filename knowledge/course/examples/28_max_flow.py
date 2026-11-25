# 章节ID: 28_max_flow
# 依赖: Python 3标准库；不需要第三方库
# 运行: python3 examples/28_max_flow.py
"""合成最大流；Edmonds-Karp第二轮确实经过反向残量边x->a。"""
from collections import deque
import json
NODES=['s','a','b','x','y','t']
EDGES=[('s','a',1),('s','b',1),('a','x',1),('a','y',1),('b','x',1),('x','t',1),('y','t',1)]
# 本例无反平行原始边和重边；通用实现应使用成对边对象/独立边ID。
c={(u,v):w for u,v,w in EDGES}
r={u:{} for u in NODES}
for u,v,w in EDGES:
    assert w>=0 and (v,u) not in c
    r[u][v]=w; r[v][u]=0
augmentations=[]; value=0
while True:
    parent={'s':None}; q=deque(['s'])
    while q and 't' not in parent:
        u=q.popleft()
        for v,cap in r[u].items():
            if cap>0 and v not in parent:
                parent[v]=u; q.append(v)
    if 't' not in parent: break
    path=['t']
    while path[-1]!='s': path.append(parent[path[-1]])
    path.reverse()
    delta=min(r[u][v] for u,v in zip(path,path[1:]))
    reverse_edges=[[u,v] for u,v in zip(path,path[1:]) if (u,v) not in c]
    for u,v in zip(path,path[1:]):
        r[u][v]-=delta; r[v][u]+=delta
    value+=delta
    augmentations.append({'path':path,'delta':delta,'reverse_edges':reverse_edges,'value_after':value})
f={(u,v):w-r[u][v] for u,v,w in EDGES}
assert all(0<=f[u,v]<=w for u,v,w in EDGES)
net={v:sum(z for (a,b),z in f.items() if a==v)-sum(z for (a,b),z in f.items() if b==v) for v in NODES}
assert all(net[v]==0 for v in NODES if v not in ['s','t'])
assert net['s']==-net['t']==value==2
reach={'s'}; q=deque(['s'])
while q:
    u=q.popleft()
    for v,cap in r[u].items():
        if cap>0 and v not in reach: reach.add(v); q.append(v)
cut_edges=[(u,v,w) for u,v,w in EDGES if u in reach and v not in reach]
cut=sum(w for u,v,w in cut_edges)
assert 't' not in reach and cut==value
assert augmentations[0]['path']==['s','a','x','t']
assert augmentations[1]['path']==['s','b','x','a','y','t']
assert augmentations[1]['reverse_edges']==[['x','a']]
assert f['a','x']==0
print(json.dumps({'capacities':EDGES,'augmentations':augmentations,'final_flows':[[u,v,f[u,v]] for u,v,w in EDGES],'net_outflow':net,'maximum_flow':value,'cut_S':sorted(reach),'cut_T':sorted(set(NODES)-reach),'cut_edges':cut_edges,'cut_capacity':cut,'capacity_and_conservation_checks':True,'reverse_edge_used':True},sort_keys=True))
