# 章节ID: 26_tsp
# 依赖: Python 3标准库；不需要第三方库
# 运行: python3 examples/26_tsp.py
"""合成四点对称度量TSP：穷举全部6条固定起点路线。"""
from itertools import permutations
import json
NODES=['A','B','C','D']
# 矩形四角，曼哈顿距离。
XY={'A':(0,0),'B':(2,0),'C':(2,1),'D':(0,1)}
def distance(u,v): return sum(abs(a-b) for a,b in zip(XY[u],XY[v]))
def length(route): return sum(distance(u,v) for u,v in zip(route,route[1:]))
assert all(distance(u,v)==distance(v,u)>=0 for u in NODES for v in NODES)
assert all(distance(u,v)<=distance(u,k)+distance(k,v) for u in NODES for v in NODES for k in NODES)
tours=[]
for p in permutations(NODES[1:]):
    route=['A',*p,'A']
    assert route[0]==route[-1] and len(set(route[:-1]))==4
    tours.append({'route':route,'length':length(route)})
best=min(t['length'] for t in tours)
optimal=[t['route'] for t in tours if t['length']==best]
assert len(tours)==6 and best==6
assert [t['length'] for t in tours]==[6,10,8,10,8,6]
# 树AD、AB、BC，总重4；加倍欧拉游走后跳过重复点。
tree=[('A','D'),('A','B'),('B','C')]
mst_weight=sum(distance(u,v) for u,v in tree)
euler=['A','D','A','B','C','B','A']
shortcut=['A','D','B','C','A']
assert mst_weight==4 and length(euler)==8 and length(shortcut)==8<=2*best
print(json.dumps({'coordinates':XY,'distance_matrix':[[distance(u,v) for v in NODES] for u in NODES],'node_order':NODES,'tours':tours,'optimal_length':best,'optimal_tours':optimal,'mst_weight':mst_weight,'doubled_walk':euler,'doubled_walk_length':length(euler),'shortcut_tour':shortcut,'shortcut_length':length(shortcut),'metric_checks':True},sort_keys=True))
