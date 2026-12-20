"""Freeze the reviewed batch for downstream CAD conversion."""
from review import root, rows, path, HEIGHT
from shapely.geometry import Polygon
import csv
if __name__ == '__main__':
    chosen = [p for p in rows if p['status']=='ok']
    if not path.exists() or len(chosen)!=50 or len({p['id'] for p in chosen})!=50:
        raise SystemExit(f'Принято {len(chosen)} из 50. Завершите отбор.')
    dest=root.parents[1]/'data'/'contours'/'batch_001.csv'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise SystemExit(f'Файл уже существует, сохранён без изменений: {dest}')
    records=[]
    for p in chosen:
        pts=p['points']
        geom=Polygon(pts)
        x,y,X,Y=geom.bounds
        if pts[0]!=pts[-1] or not geom.is_valid or geom.interiors or max(X-x,Y-y)>100:
            raise SystemExit('Проверьте контур '+p['id'])
        records.extend([p['id'],p['family'],p['seed'],p['rev'],HEIGHT,i,a,b] for i,(a,b) in enumerate(pts))
    with dest.open('x',encoding='utf8',newline='') as h:
        writer=csv.writer(h)
        writer.writerow('part_id family seed revision height_mm point_index x_mm y_mm'.split())
        writer.writerows(records)
    print(dest)
