from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import json,io,threading
import numpy as np
from features import load_audio,SR
from engine import Engine,ROOT,NAMES
MAX=32*1024*1024
lock=threading.Lock(); cached=None; stamp=None

def model():
    global cached,stamp
    path=ROOT/'models'/'manifest.json'
    with lock:
        s=path.stat().st_mtime_ns
        if s!=stamp: cached=Engine(); stamp=s
        return cached

class Handler(BaseHTTPRequestHandler):
    def send_json(self,obj,status=200):
        b=json.dumps(obj,allow_nan=False).encode(); self.send_response(status); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path=='/api/status':
            try: m=model(); self.send_json({'ready':True,**m.meta,'models':NAMES})
            except FileNotFoundError: self.send_json({'ready':False,'message':'No trained model files. Download a labeled dataset and run train.py.'})
            except Exception as e: self.send_json({'ready':False,'message':str(e)})
        elif self.path in ('/','/index.html'):
            b=(ROOT/'web'/'index.html').read_bytes(); self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
        else: self.send_error(404)
    def do_POST(self):
        if self.path!='/api/predict': return self.send_error(404)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=MAX: raise ValueError('File must be smaller than 32 MB')
            a=load_audio(io.BytesIO(self.rfile.read(n)))
            if len(a)<8000: raise ValueError('Record at least 0.5 seconds')
            if len(a)>SR*120: raise ValueError('Maximum duration: 120 seconds')
            if np.std(a)<1e-5: raise ValueError('Audio is silent or too quiet')
            if np.mean(np.abs(a)>=.999)>.05: raise ValueError('Excessive clipping: record again')
            # Reject severely low quality input windows, not just entire file.
            from features import windows
            if any(np.std(w)<1e-5 or np.mean(np.abs(w)>=.999)>.05 for w in windows(a,limit=60)):
                raise ValueError('Recording includes silent or heavily clipped windows; trim and retry')
            try: m=model()
            except FileNotFoundError: return self.send_json({'error':'Train models first; no real diagnosis is available.'},409)
            out,f,nw=m.predict(a); p=out['ensemble']; winner=int(p.argmax()); agree=sum(int(v.argmax())==winner for k,v in out.items() if k!='ensemble'); threshold=.65
            step=max(1,len(a)//800); wave=a[::step][:800].tolist()
            self.send_json({'labels':m.labels,'scores':{k:v.tolist() for k,v in out.items()},'winner':m.labels[winner],'score':float(p[winner]),'agreement':agree,'uncertain':bool(p[winner]<threshold or agree<3),'duration':len(a)/SR,'windows':nw,'wave':wave,'sdp':f['sdp'][0].tolist(),'mel':f['mel'][0].tolist()})
        except Exception as e: self.send_json({'error':str(e)},400)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--port',type=int,default=8000); args=ap.parse_args()
    print(f'EngineSense AI: http://localhost:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
