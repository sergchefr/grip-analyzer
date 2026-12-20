"""Planar profiles for the Kubik gripper. Dimensions in millimetres."""
from math import sin, cos, tau, ceil, hypot
import random
from shapely.geometry import Polygon, Point, box, MultiPoint
from shapely.affinity import scale, translate
from shapely.geometry.polygon import orient

SEED = 28031
HEIGHT = 30
MAX_AXIS = 100
JAW = 25
# name, count
FAMILIES = [('Базовые',6),('Выпуклые',7),('С выемками',8),
            ('Плавные',10),('Составные',10),('Профильные',9)]
PLAN = [(f,i) for f,(_,n) in enumerate(FAMILIES) for i in range(n)]

def radial(n, fn):
    pts=[]
    for i in range(n):
        t=tau*i/n
        r=fn(t)
        pts.append((r*cos(t),r*sin(t)))
    return Polygon(pts)

def shape(f,i,r):
    u=r.uniform
    if f==0:
        a,b=u(.04,.44),u(.54,.96)
        return [box(0,0,1,1),Polygon([(0,0),(1,0),(a,1)]),
                Polygon([(0,0),(1,0),(b,1),(a,1)]),
                Polygon([(0,0),(1-a,0),(1,1),(a,1)]),
                Point(0,0).buffer(1,quad_segs=72),box(0,0,1,1).buffer(u(.18,.7),quad_segs=32)][i]
    if f==1:
        return MultiPoint([(u(-1,1),u(-1,1)) for _ in range(r.randint(7,22))]).convex_hull
    if f==2:
        n=2*r.randint(3,6)
        radii=[u(.45,.75) if j%2 else u(.84,1) for j in range(n)]
        return radial(n,lambda t:radii[round(t*n/tau)%n])
    if f==3:
        waves=[(k,u(.32,.68)/k,u(0,tau)) for k in range(2,r.randint(4,8))]
        return radial(360,lambda t:1+sum(a*cos(k*t+b) for k,a,b in waves))
    if f==4:
        p=box(0,0,1,1)
        for j in range(1+i%3):
            x,y=[(u(.26,.74),1),(u(.26,.74),0),(1,u(.26,.74))][j]
            q=Point(x,y).buffer(u(.16,.36),quad_segs=40)
            p=p.difference(q) if (i+j)%3 else p.union(q)
        return p
    a,b,c=u(.23,.41),u(.23,.41),u(.22,.38)
    return [box(0,0,a,1).union(box(0,0,1,b)),
            box(.5-a/2,0,.5+a/2,1).union(box(0,1-b,1,1)),
            box(0,0,1,1).difference(box(a,b,1-c,1.1)),
            box(0,0,1,1).difference(box(a,-.1,1-c,b)).difference(box(a,1-b,1-c,1.1)),
            box(a,0,1-c,1).union(box(0,b,1,1-b)),
            box(0,0,1,b).union(box(0,0,1-c,.68)).union(box(0,0,a,1)),
            Point(0,0).buffer(a,quad_segs=36).union(box(0,-.1,1,.1)).union(Point(1,0).buffer(c,quad_segs=36)),
            box(0,0,1,1).difference(box(a,b,1.1,1-c)),
            box(0,0,1,b).union(box(a,0,1-c,1)).union(box(0,1-c,1,1))][i]

def generate(slot,rev=0,seed=SEED):
    f,i=PLAN[slot]
    key=seed*1000000000+rev*100+slot
    r=random.Random(key)
    for _ in range(500):
        p=shape(f,i,r)
        if p.geom_type!='Polygon' or p.interiors or not p.is_valid: continue
        x,y,X,Y=p.bounds
        size=round(30+14*((slot*3)%5+r.random()),2)
        dims=[size,size*r.uniform(.52,1)]
        if slot%2: dims.reverse()
        p=scale(p,dims[0]/(X-x),dims[1]/(Y-y),origin=(0,0))
        if f in (1,2,5) and r.random()<.42:
            b=r.uniform(1,3)
            p=p.buffer(-b).buffer(b,quad_segs=16)
        p=p.simplify(.025,preserve_topology=True)
        if p.is_empty or p.geom_type!='Polygon' or p.interiors: continue
        p=orient(translate(p,-p.centroid.x,-p.centroid.y),sign=1)
        xy=[[round(x,6),round(y,6)] for x,y in p.exterior.coords]
        p=Polygon(xy)
        if not p.is_valid or p.area<150 or not p.exterior.is_ccw: continue
        a,b,c,d=p.bounds
        if max(c-a,d-b)>MAX_AXIS or min(c-a,d-b)<14: continue
        core=p.buffer(-2.5)
        if core.is_empty or core.geom_type!='Polygon': continue
        if min(hypot(x-X,y-Y) for (x,y),(X,Y) in zip(xy,xy[1:]))<.01:continue
        return dict(id=f'part_{slot+7:03}',family=FAMILIES[f][0],rev=rev,seed=key,
                    width=c-a,depth=d-b,area=p.area,points=xy,status='pending')
    raise ValueError('Не удалось получить допустимый контур')

if __name__=='__main__':
    import sys,json
    from pathlib import Path
    dest=Path(__file__).with_name('batch.json')
    if dest.exists(): sys.exit('batch.json уже существует. Для новой партии создайте отдельную копию папки без batch.json и approved.csv.')
    dest.write_text(json.dumps([generate(i) for i in range(len(PLAN))],ensure_ascii=False),encoding='utf8')
