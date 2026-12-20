from generator import generate, PLAN, JAW, HEIGHT
from pathlib import Path
import webbrowser, json, csv, secrets, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
root=Path(__file__).resolve().parent
path=root/'batch.json'
rows=json.loads(path.read_text(encoding='utf8')) if path.exists() else json.loads((root/'initial_50.json').read_text(encoding='utf8'))
history=[]
token=secrets.token_urlsafe(24)

def save():
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
    tmp.replace(path)
    tmp=root/'approved.tmp'
    with tmp.open('w',encoding='utf8',newline='') as h:
        w=csv.writer(h)
        w.writerow('part_id family seed revision height_mm point_index x_mm y_mm'.split())
        for part in rows:
            if part['status']=='ok':
                for i,(x,y) in enumerate(part['points']):
                    w.writerow([part['id'],part['family'],part['seed'],part['rev'],HEIGHT,i,x,y])
    tmp.replace(root/'approved.csv')

class Handler(BaseHTTPRequestHandler):
    def send(self,data,kind='application/json',status=200):
        b=data.encode('utf8')
        self.send_response(status)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path!='/':return self.send_error(404)
        self.send((root/'review.html').read_text(encoding='utf8').replace('TOKEN',token).replace('BATCH',json.dumps(rows)).replace('JAW_MM',str(JAW)).replace('HEIGHT_MM',str(HEIGHT)),'text/html')
    def do_POST(self):
        if self.path!='/edit' or self.headers.get('X-Key')!=token:return self.send_error(403)
        i,act=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if not isinstance(i,int) or not 0<=i<len(rows):return self.send_error(400)
        if act=='undo':
            if not history:return self.send('История пуста','text/plain',400)
            i,rows_old=history.pop()
            rows[i]=rows_old
        else:
            old=rows[i]
            if act=='new':v=generate(i,old['rev']+1)
            elif act in ('ok','pending','later'):v=dict(old,status=act)
            else:return self.send_error(400)
            history.append((i,old))
            rows[i]=v
        try:save()
        except OSError as e:return self.send('Ошибка сохранения. Закройте approved.csv и повторите действие. '+str(e),'text/plain',500)
        self.send(json.dumps([i,rows,len(history)]))
if __name__=='__main__':
    save()
    with HTTPServer(('127.0.0.1',0),Handler) as server:
        url='http://127.0.0.1:'+str(server.server_port)
        print(url,flush=True)
        if '--no-browser' not in sys.argv:webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
