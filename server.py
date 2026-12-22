"""Offline desktop studio. Bound to IPv4 loopback only."""
from __future__ import annotations
import argparse,base64,gzip,io,json,mimetypes,os,re,shutil,sys,tempfile,threading,time,traceback,uuid,webbrowser,zipfile
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from urllib.parse import parse_qs,urlsplit
import h5py
import service
import numpy as np
from PIL import Image
from prompt import parse,EXAMPLE
from batch import generate

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'runs'
WEB=ROOT/'web'
DEMO=ROOT/'demo'
JOBS={}
POOL=ThreadPoolExecutor(1)
LOCK=threading.Lock()
DEMO_IDS={'example','open'}

def locate(name):
    if name in DEMO_IDS: return DEMO/(name+'.h5')
    if re.fullmatch('[a-f0-9]{12}-[0-9]{4}',name):
        group,index=name.split('-')
        return RUNS/group/(index+'.h5')
    raise ValueError('Episode not found')

def episode(path,brief=False):
    with h5py.File(path,'r') as h:
        data={k:json.loads(h.attrs[k]) for k in ['scene','config','summary'] if k in h.attrs}
        data['size']=path.stat().st_size
        data['created']=path.stat().st_mtime
        data['channels']={k:list(h[k].shape) for k in h.keys() if isinstance(h[k],h5py.Dataset)}
        if not brief:
            for k in ('phase','qpos','qvel','action','force','tcp','time','objects','links','tactile','error','target','achieved'):
                if k in h and isinstance(h[k],h5py.Dataset):
                    data[k]=np.round(h[k][:].astype(np.float64),6).tolist()
    if 'summary' not in data:raise ValueError('Episode missing measurements')
    return data

def browse(allowed=None):
    records=[]
    for folder in sorted((p for p in RUNS.iterdir() if p.is_dir() and re.fullmatch('[a-f0-9]{12}',p.name)),key=lambda p:p.stat().st_mtime,reverse=True):
        if allowed is not None and folder.name not in allowed: continue
        for p in sorted(folder.glob('????.h5')):
            records.append((folder.name+'-'+p.stem,p))
    records.extend((key,locate(key)) for key in ('example','open') if locate(key).exists())
    result=[]
    for key,path in records:
        r=episode(path,brief=True)
        result.append({k:r[k] for k in ['summary','config','size','created'] if k in r}|{'id':key})
    return result

def sheet(path,key):
    if key not in ['rgb','wrist_rgb','depth','segmentation','onboard_rgb','robot_rgb','rgb_onboard']:raise ValueError('Unknown stream')
    with h5py.File(path,'r') as h:
        ds=h[key]
        n,height,width=ds.shape[:3]
        cols=int(np.ceil(np.sqrt(n)))
        out=Image.new('RGB',(cols*width,((n+cols-1)//cols)*height))
        if key=='depth':
            palette=np.array([[27,17,61],[78,57,156],[44,124,195],[45,199,176],[241,243,131]])
            lut=np.stack([np.interp(np.arange(256),np.linspace(0,255,5),c) for c in palette.T],axis=1).astype('uint8')
        elif key=='segmentation':
            lut=np.array([[31,29,44],[127,115,171],[237,235,249],[251,106,82],[54,210,167],[231,181,64],[86,146,247],[255,163,220],[190,220,80]],np.uint8)
        for i in range(n):
            a=ds[i]
            if key=='depth':
                near=ds.attrs.get('preview_near',.35)
                far=ds.attrs.get('preview_far',1.55)
                a=lut[np.clip((far-a)*255/(far-near),0,255).astype('uint8')]
            elif key=='segmentation':a=lut[a]
            out.paste(Image.fromarray(a),(i%cols*width,i//cols*height))
    b=io.BytesIO()
    out.save(b,format='JPEG',quality=93)
    return b.getvalue()

def secondary(kind,seed,path):
    from robots_lab import generate
    score=generate(kind,seed,path)
    with h5py.File(path,'a') as h:
        if 'summary' not in h.attrs:h.attrs['summary']=json.dumps(score)
        if 'config' not in h.attrs:h.attrs['config']=json.dumps(dict(seed=seed,prompt=score['task']))
    return score

def counterfactual(source,path,keep_open):
    from studio_engine.predict import predict, compare
    summary=predict(source,path,keep_open=keep_open)
    return summary,compare(source,path)

def run_job(uid,spec):
    state=JOBS[uid]
    out=RUNS/uid
    try:
        out.mkdir(exist_ok=False)
        state.update(status='running')
        kind=spec.get('kind','panda')
        if kind=='panda':
            cfg=parse(spec.get('prompt',EXAMPLE),spec)
            count=int(spec.get('count',1))
            if not 1<=count<=12:raise ValueError('Choose 1 to 12 episodes.')
            if shutil.disk_usage(RUNS).free<100_000_000*count:raise ValueError('Free more storage before rendering.')
            meta=generate(cfg,out,count,callback=lambda score,n,total:state.update(done=n,total=total))
            state.update(ids=[uid+f'-{j:04d}' for j in range(count)],passed=meta['successes'])
        elif kind in ('arm','mobile','humanoid','replay','keep_open'):
            path=out/'0000.h5'
            with ProcessPoolExecutor(1) as worker:
                if kind in ('replay','keep_open'):
                    source=locate(spec['source'])
                    score,metrics=worker.submit(counterfactual,source,path,kind=='keep_open').result()
                    (out/'comparison.json').write_text(json.dumps(metrics,indent=2))
                    state.update(metrics=metrics)
                else:
                    score=worker.submit(secondary,kind,int(spec.get('seed',0)),path).result()
            state.update(ids=[uid+'-0000'],passed=int(score['success']))
        elif kind=='photo':
            from preview import estimate
            estimate(base64.b64decode(spec['image'],validate=True),spec['route'],float(spec['amount']),out,spec.get('mode','geometry'))
            state.update(preview='/api/photo/'+uid,download='/api/frames/'+uid)
        else: raise ValueError('Unknown task')
        state.update(status='done',done=state['total'])
    except Exception as exc:
        traceback.print_exc()
        state.update(status='error',error=str(exc))

def archive(ids,kind):
    if not 1<=len(ids)<=48:raise ValueError('Select 1 to 48 episodes')
    paths=[locate(key) for key in ids]
    with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
        temp=Path(tmp)
        result=temp/'dataset.zip'
        with zipfile.ZipFile(result,'w',compression=zipfile.ZIP_STORED) as z:
            if kind=='lerobot':
                from lerobot_agent import export
                root=export(paths,temp/'dataset')
                for f in sorted(root.rglob('*')):
                    if f.is_file():z.write(f,f.relative_to(temp))
            else:
                for name,path in zip(ids,paths):z.write(path,name+'.h5')
                z.writestr('manifest.json',json.dumps({key:episode(p,True) for key,p in zip(ids,paths)},indent=2))
        yield result

class Handler(BaseHTTPRequestHandler):
    ancestors = "'none'"
    hosted = False
    def visible(self):
        return None
    def reserve(self, uid, req):
        pass
    def check(self):
        hosts=['127.0.0.1:'+str(self.server.server_port),'localhost:'+str(self.server.server_port)]
        host=self.headers.get('Host')
        if host not in hosts or self.headers.get('Origin','http://'+host)!='http://'+host:raise ValueError('Local requests only')
    def emit(self,body,content_type,status=200,filename=None,cache=False):
        self.send_response(status)
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',f"default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; frame-ancestors {self.ancestors}; object-src 'none'; connect-src 'self' blob: data:")
        self.send_header('Cache-Control','private, max-age=86400' if cache else 'no-store')
        self.send_header('Content-Type',content_type)
        if filename:self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
        if isinstance(body,Path):size=body.stat().st_size
        else:
            if len(body)>2000 and 'gzip' in self.headers.get('Accept-Encoding','') and 'json' in content_type:
                body=gzip.compress(body,compresslevel=3)
                self.send_header('Content-Encoding','gzip')
            size=len(body)
        self.send_header('Content-Length',str(size))
        self.end_headers()
        if isinstance(body,Path):
            with body.open('rb') as f:shutil.copyfileobj(f,self.wfile)
        else:self.wfile.write(body)

    def data(self,obj,status=200):self.emit(json.dumps(obj,allow_nan=False).encode(),'application/json',status)

    def do_POST(self):
        try:
            self.check()
            if self.headers.get_content_type()!='application/json':raise ValueError('Send a JSON object')
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<16000000:raise ValueError('Use a JSON body of 1 to 15,999,999 bytes')
            req=json.loads(self.rfile.read(size))
            if not isinstance(req, dict): raise ValueError("Expected a JSON object")
            if self.path in ("/api/v1/compare", "/api/v1/predict"):
                if not service.SLOTS.acquire(blocking=False):
                    return self.data({"error":"Busy. Retry after one request completes."},429)
                try:
                    if self.path == "/api/v1/compare":
                        return self.data(service.compare(req))
                    return self.emit(service.forecast(req),"application/zip",filename="prediction.zip")
                except OSError as exc:
                    if "libfastsyn" in str(exc) or "libhandheld" in str(exc):
                        return self.data({"error":"Run make native to build CPU libraries."},503)
                    raise
                finally:
                    service.SLOTS.release()
            if self.path=='/api/parse' :return self.data(parse(req['prompt'],req))
            if self.path!='/api/start':raise ValueError('Unknown command')
            if req.get('kind','panda')=='panda':parse(req['prompt'],req)
            if len([v for v in JOBS.values() if v['status'] in ('running','queued')])>=4:raise ValueError('Wait for queued tasks to finish')
            uid=uuid.uuid4().hex[:12]
            total=int(req.get('count',1))
            self.reserve(uid,req)
            JOBS[uid]=dict(status='queued',total=total,done=0,id=uid)
            POOL.submit(run_job,uid,req)
            self.data(dict(id=uid))
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as e:self.data(dict(error=str(e)),400)

    def do_GET(self):
        try:
            self.check()
            uri=urlsplit(self.path)
            args=parse_qs(uri.query)
            path=uri.path
            if path == "/api/v1/health":
                return self.data(dict(version=service.kinetic.VERSION, status="ok",
                            native=all((ROOT/"benchmark"/f"lib{k}.so").exists()
                                       for k in ("handheld","fastsyn"))))
            if path == "/api/v1/benchmarks":
                return self.data(service.evidence())
            if path == "/api/v1/fresh.csv":
                return self.emit(ROOT/"control_lab/results/precision/fresh.csv","text/csv",filename="fresh.csv")
            if path == "/benchmark.html":
                path = "/films.html" if (WEB/"films.html").is_file() else "/results.html"
            if path=='/api/list' :return self.data(browse(self.visible()))
            if path=='/api/memory':
                return self.emit(ROOT/'memory_lab'/'results'/'revisit.png','image/png')
            if path=='/api/memory.csv':
                return self.emit(ROOT/'memory_lab'/'results'/'trials.csv','text/csv',filename='revisit.csv')
            if path=='/api/evidence':
                return self.data({k:json.loads((ROOT/'tests'/(k+'.json')).read_text()) for k in ['standard','stress']}|{'example':json.loads((DEMO/'comparison.json').read_text())})
            if path=='/api/firm-stress.csv':
                return self.emit(ROOT/'control_lab'/'results'/'stress.csv','text/csv',filename='firm-stress.csv')
            if path in ('/api/standard.csv','/api/stress.csv'):
                return self.emit(ROOT/'tests'/path[5:],'text/csv',filename=path[5:])
            if path in ('/api/archive','/api/lerobot'):
                kind=path.split('/')[-1]
                with LOCK:
                    for f in archive(args['ids'][0].split(','),kind):self.emit(f,'application/zip',filename='kinetic-'+kind+'.zip')
                return
            if path.startswith('/api/'):
                _,_,what,key=path.split('/')
                if what=='job':return self.data(JOBS[key].copy())
                if what in ('photo','frames') and re.fullmatch('[0-9a-f]{12}',key):
                    if what=='photo':return self.emit(RUNS/key/'orbit.webp','image/webp')
                    return self.emit(RUNS/key/'frames.zip','application/zip',filename='kinetic-view.zip')
                f=locate(key)
                if what=='episode':return self.data(episode(f))
                if what=='file':return self.emit(f,'application/x-hdf5',filename='kinetic-'+key+'.h5')
                if what=='stream':return self.emit(sheet(f,args['view'][0]),'image/jpeg',cache=True)
            if path=='/':path='/index.html'
            if not re.fullmatch('/[a-z0-9.\\-]+',path):raise FileNotFoundError()
            f=WEB/path[1:]
            if not f.is_file():raise FileNotFoundError()
            if self.hosted and path == '/index.html':
                html=f.read_text().replace('<body>', '<body data-hosted="true">')
                html=html.replace('Local CPU', 'Benchmarks').replace('max="12" value="1" id="count"', 'max="3" value="1" id="count"')
                html=html.replace('One pick and place task per episode.', 'Shared CPU · Save results within 30 min.')
                return self.emit(html.encode(),'text/html; charset=utf-8')
            self.emit(f,mimetypes.guess_type(f.name)[0] or 'application/octet-stream',cache=f.suffix in ('.woff2','.glb'))
        except (BrokenPipeError,ConnectionResetError):pass
        except FileNotFoundError:self.data(dict(error='No such episode or asset'),404)
        except Exception as e:self.data(dict(error=str(e)),400)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=8791)
    p.add_argument('--open',action='store_true')
    args=p.parse_args()
    RUNS.mkdir(exist_ok=True)
    try:server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    except OSError:server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    url='http://127.0.0.1:'+str(server.server_port)+'/'
    print('Kinetic Studio  '+url,flush=True)
    if args.open:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=='__main__':main()
