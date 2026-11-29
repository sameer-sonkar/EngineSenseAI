"""Export the trained compact MLP as C++ constants, plus optional int8 LiteRT model."""
import argparse,json,pathlib,shutil
import numpy as np,joblib
from features import EDGES
from engine import ROOT

def cfloat(v):
    s=format(float(v),'.9g'); return s+('f' if '.' in s or 'e' in s.lower() else '.0f')
def arr(name,a):
    a=np.asarray(a); return f'static const float {name}[{a.size}] = {{'+','.join(map(cfloat,a.ravel()))+'};\n'
def main():
    p=argparse.ArgumentParser();p.add_argument('--models',type=pathlib.Path,default=ROOT/'models');p.add_argument('--out',type=pathlib.Path,default=ROOT/'firmware'/'esp32_engine');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((a.models/'manifest.json').read_text()); m=joblib.load(a.models/'tiny.joblib'); sc,net=m.steps[0][1],m.steps[1][1]; labels=meta['labels']; assert list(net.classes_)==list(range(len(labels)))
    w=list(net.coefs_); b=list(net.intercepts_)
    if len(labels)==2:
        w[-1]=np.c_[np.zeros(w[-1].shape[0]),w[-1]]; b[-1]=np.r_[0,b[-1]]
    h='#pragma once\n'+f'constexpr int CLASS_COUNT={len(labels)};\nconstexpr int H1={w[0].shape[1]}, H2={w[1].shape[1]};\n'
    h+='static const char* const LABELS[] = {'+','.join(json.dumps(x,ensure_ascii=False) for x in labels)+'};\n'
    h+='static const int BAND_EDGES[33] = {'+','.join(map(str,EDGES))+'};\n'+arr('MEAN',sc.mean_)+arr('SCALE',sc.scale_)
    for i in range(3): h+=arr(f'W{i+1}',w[i])+arr(f'B{i+1}',b[i])
    (a.out/'model_data.h').write_text(h,encoding='utf-8'); print('Exported',a.out/'model_data.h','float32 network parameters',sum(x.size for x in w+b),'bytes',4*sum(x.size for x in w+b))
    core=ROOT/'firmware'/'esp32_engine'/'engine_core.h'
    if core.resolve()!=(a.out/'engine_core.h').resolve(): shutil.copy(core,a.out/'engine_core.h')
if __name__=='__main__': main()
