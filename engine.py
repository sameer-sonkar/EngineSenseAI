import json, pathlib, numpy as np, joblib, torch
from torch import nn
from features import extract,windows
ROOT=pathlib.Path(__file__).resolve().parent
NAMES={'svm':'FFT + SVM','rf':'MFCC + Random Forest','sdp':'SDP + CNN','mel':'Log-Mel + CNN','tiny':'TinyML MLP'}
KEYS={'svm':'fft','rf':'mfcc','sdp':'sdp','mel':'mel','tiny':'fft'}
class CNN(nn.Module):
    def __init__(self,n):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,24,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(216,32),nn.ReLU(),nn.Linear(32,n))
    def forward(self,x): return self.net(x)
class Engine:
    def __init__(self,root=ROOT/'models'):
        self.root=pathlib.Path(root); self.meta=json.loads((self.root/'manifest.json').read_text()); self.labels=self.meta['labels']; self.models={}
        for name in NAMES:
            if name in ('sdp','mel'):
                m=CNN(len(self.labels)); m.load_state_dict(torch.load(self.root/f'{name}.pt',map_location='cpu',weights_only=True)); m.eval()
            else: m=joblib.load(self.root/f'{name}.joblib')
            self.models[name]=m
    def predict(self,a):
        ws=windows(a,limit=60); f=[extract(w) for w in ws]; out={}
        for k,m in self.models.items():
            x=np.stack([v[KEYS[k]] for v in f]);
            if k in ('sdp','mel'):
                with torch.no_grad(): p=torch.softmax(m(torch.from_numpy(x)),1).numpy()
            else: p=m.predict_proba(x)
            out[k]=p.mean(0)
        out['ensemble']=np.mean(list(out.values()),axis=0)
        return out,f[0],len(ws)
