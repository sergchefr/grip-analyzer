from review import root,rows
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1030" viewBox="0 0 1600 1030"><rect width="100%" height="100%" fill="#eef2f1"/><g font-family="DejaVu Sans" fill="#163449"><text x="30" y="46" font-size="27" font-weight="bold">Кубик  /  50 контуров</text><text x="800" y="44" font-size="19">Центр масс отмечен красным    ·    Высота 30 мм    ·    Губка 25 мм</text><path d="M1515 38h32" stroke="#163449" stroke-width="4"/>']
for i,d in enumerate(rows):
    x=20+(i%10)*156
    y=75+(i//10)*188
    pts=d['points']
    cx,cy=[(max(v)+min(v))/2 for v in zip(*pts)]
    col=['#7CC8BC','#70A4CC','#E8B068','#7CC8BC','#70A4CC','#E8B068'][next(j for j,k in enumerate([6,13,21,31,41,50]) if i<k)]
    pairs=' '.join(f'{a},{b}' for a,b in pts)
    s.append(f'''<g transform="translate({x} {y})"><rect width="148" height="178" rx="9" fill="white"/><text x="10" y="21" font-size="15">{d['id']}</text><g transform="translate(74 89) scale(1.28 -1.28) translate({-cx} {-cy})"><polygon points="{pairs}" stroke="#184959" fill="{col}" stroke-width="1"/><circle r="2.4" fill="#cb3921"/></g><text x="74" y="167" text-anchor="middle" font-size="13">{d['width']:.1f} × {d['depth']:.1f} мм</text></g>''')
(root/'catalog.svg').write_text(''.join(s)+'</g></svg>',encoding='utf8')
