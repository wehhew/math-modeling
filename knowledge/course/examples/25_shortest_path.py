# 章节ID: 25_shortest_path
# 依赖: Python 3标准库；不需要第三方库
# 运行: python3 examples/25_shortest_path.py
"""合成有向图；Dijkstra、Bellman-Ford与Floyd交叉核验。"""
import heapq
import json
from math import inf
NODES = ['S','A','B','C','T']
EDGES = [('S','A',4),('S','B',1),('B','A',2),('A','C',1),('B','C',5),('C','T',3),('A','T',7),('B','T',10)]

def dijkstra(nodes, edges, source):
    if any(w<0 for _,_,w in edges):
        raise ValueError('Dijkstra requires nonnegative weights')
    adj={v:[] for v in nodes}
    for u,v,w in edges: adj[u].append((v,w))
    d={v:inf for v in nodes}; d[source]=0
    parent={}; heap=[(0,source)]; order=[]
    while heap:
        du,u=heapq.heappop(heap)
        if du!=d[u]: continue
        order.append(u)
        for v,w in adj[u]:
            if du+w<d[v]:
                d[v]=du+w; parent[v]=u
                heapq.heappush(heap,(d[v],v))
    return d,parent,order

def bellman_ford(nodes, edges, source):
    d={v:inf for v in nodes}; d[source]=0
    for _ in range(len(nodes)-1):
        changed=False
        for u,v,w in edges:
            if d[u]!=inf and d[u]+w<d[v]:
                d[v]=d[u]+w; changed=True
        if not changed: break
    affected={v for u,v,w in edges if d[u]!=inf and d[u]+w<d[v]}
    for _ in nodes:
        for u,v,_ in edges:
            if u in affected: affected.add(v)
    return d,affected

def floyd(nodes, edges):
    d={u:{v:(0 if u==v else inf) for v in nodes} for u in nodes}
    for u,v,w in edges: d[u][v]=min(d[u][v],w)
    for k in nodes:
        for u in nodes:
            for v in nodes:
                if d[u][k]!=inf and d[k][v]!=inf:
                    d[u][v]=min(d[u][v],d[u][k]+d[k][v])
    negative={k for k in nodes if d[k][k]<0}
    affected={(u,v) for u in nodes for v in nodes if any(d[u][k]!=inf and d[k][v]!=inf for k in negative)}
    return d,affected

d,parent,order=dijkstra(NODES,EDGES,'S')
path=['T']
while path[-1]!='S': path.append(parent[path[-1]])
path.reverse()
bf,affected=bellman_ford(NODES,EDGES,'S')
fw,fw_bad=floyd(NODES,EDGES)
assert d==bf==fw['S']=={'S':0,'A':3,'B':1,'C':4,'T':7}
assert not affected and not fw_bad
assert path==['S','B','A','C','T']
assert sum(next(w for a,b,w in EDGES if a==u and b==v) for u,v in zip(path,path[1:]))==7
neg=[('S','A',4),('S','B',5),('A','B',-2),('B','T',3),('A','T',6)]
nd,na=bellman_ford(['S','A','B','T'],neg,'S')
assert nd['T']==5 and not na
cyclic=neg+[('B','A',1)]
_,bad=bellman_ford(['S','A','B','T'],cyclic,'S')
_,bad_pairs=floyd(['S','A','B','T'],cyclic)
assert bad=={'A','B','T'} and ('S','T') in bad_pairs
_,unreachable_bad=bellman_ford(['S','A','B','C','T','X','Y'],EDGES+[('X','Y',-2),('Y','X',1)],'S')
assert not unreachable_bad
rejected=False
try: dijkstra(['S','A','B','T'],neg,'S')
except ValueError: rejected=True
assert rejected
print(json.dumps({'distances':d,'path':path,'settled_order':order,'floyd_matrix':[[None if fw[u][v]==inf else fw[u][v] for v in NODES] for u in NODES],'floyd_node_order':NODES,'negative_edge_T_distance':nd['T'],'reachable_negative_cycle_affected':sorted(bad),'unreachable_negative_cycle_ignored':True,'dijkstra_negative_rejected':rejected,'cross_checks':True},sort_keys=True))
