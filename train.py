import argparse,csv,json,pathlib,random
import numpy as np, joblib,torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from features import load_audio,windows,extract
from engine import ROOT,CNN,KEYS

def scan(root,manifest):
    if manifest:
        with open(manifest,encoding='utf-8-sig') as f: return [(root/r['path'],r['label'],r['group']) for r in csv.DictReader(f)]
    return [(p,p.parent.name,str(p.resolve())) for p in sorted(root.rglob('*')) if p.suffix.lower() in ('.wav','.flac','.ogg')]

def split(y,g):
    allclasses=set(y); dummy=np.zeros(len(y))
    for i,(dev,te) in enumerate(GroupShuffleSplit(n_splits=100,test_size=.2,random_state=42).split(dummy,y,g)):
        if set(y[te])!=allclasses or set(y[dev])!=allclasses: continue
        for tr,va in GroupShuffleSplit(n_splits=30,test_size=.2,random_state=43+i).split(dummy[dev],y[dev],g[dev]):
            if set(y[dev[tr]])==allclasses and set(y[dev[va]])==allclasses: return dev[tr],dev[va],te
    raise ValueError('Cannot create group-disjoint splits covering all classes. Supply more independent recording groups per class.')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=pathlib.Path,required=True); ap.add_argument('--manifest',type=pathlib.Path); ap.add_argument('--out',type=pathlib.Path,default=ROOT/'models'); ap.add_argument('--calibration',action='store_true'); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--max-windows',type=int,default=20); args=ap.parse_args()
    if args.epochs<1 or args.max_windows<1: ap.error('epochs and max-windows must be positive')
    np.random.seed(42); torch.manual_seed(42); random.seed(42); torch.set_num_threads(min(4,torch.get_num_threads()))
    rows=scan(args.data,args.manifest); labels=sorted(set(l for _,l,_ in rows)); print('Labels:',labels,flush=True)
    if len(labels)<2: raise ValueError('Need at least two labeled class folders or a label manifest')
    F=[]; y=[]; g=[]
    for idx,(path,label,group) in enumerate(rows):
        try:
            audio=load_audio(path)
            for w in windows(audio,args.max_windows):
                if np.std(w)<1e-5 or np.mean(np.abs(w)>=.999)>.05: continue
                F.append(extract(w)); y.append(labels.index(label)); g.append(group)
        except Exception as e: print('Skipped',path,e)
        if idx%100==0: print(f'Processed {idx+1}/{len(rows)} files',flush=True)
    y=np.array(y); g=np.array(g); X={k:np.stack([f[k] for f in F]) for k in ('fft','mfcc','sdp','mel')}; del F
    if set(y)!=set(range(len(labels))): raise ValueError('At least one class has no usable audio')
    tr,va,te=split(y,g); args.out.mkdir(parents=True,exist_ok=True)
    if args.calibration: np.save(args.out/'calibration.npy',X['fft'][tr][:1000])
    # Manifest written last; a failed run cannot advertise a newly complete set.
    (args.out/'manifest.json').unlink(missing_ok=True)
    preds={}; valid={}; metrics={}
    models={'svm':make_pipeline(StandardScaler(),SVC(C=3,probability=True,random_state=42)), 'rf':RandomForestClassifier(n_estimators=180,random_state=42,n_jobs=-1,class_weight='balanced'), 'tiny':make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),max_iter=250,random_state=42))}
    for name,m in models.items():
        x=X[KEYS[name]]; m.fit(x[tr],y[tr]); preds[name]=m.predict_proba(x[te]); valid[name]=m.predict_proba(x[va]); joblib.dump(m,args.out/f'{name}.joblib')
    for name in ('sdp','mel'):
        x=torch.from_numpy(X[name]); target=torch.from_numpy(y).long(); model=CNN(len(labels)); opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4); loss=nn.CrossEntropyLoss(); best=-1; state=None
        for ep in range(args.epochs):
            model.train()
            for b in np.array_split(np.random.permutation(tr),max(1,int(np.ceil(len(tr)/64)))):
                opt.zero_grad(); l=loss(model(x[b]),target[b]); l.backward(); opt.step()
            model.eval()
            with torch.no_grad(): acc=float((model(x[va]).argmax(1)==target[va]).float().mean())
            if acc>best: best=acc; state={k:v.detach().clone() for k,v in model.state_dict().items()}
            print(name,'epoch',ep+1,'val',round(acc,3),flush=True)
        model.load_state_dict(state); model.eval(); torch.save(state,args.out/f'{name}.pt')
        with torch.no_grad(): preds[name]=torch.softmax(model(x[te]),1).numpy(); valid[name]=torch.softmax(model(x[va]),1).numpy()
    preds['ensemble']=np.mean(list(preds.values()),axis=0); valid['ensemble']=np.mean(list(valid.values()),axis=0)
    for name,p in preds.items():
        yp=p.argmax(1); metrics[name]={'accuracy':float(accuracy_score(y[te],yp)),'macro_f1':float(f1_score(y[te],yp,average='macro')),'validation_accuracy':float(accuracy_score(y[va],valid[name].argmax(1))),'confusion_matrix':confusion_matrix(y[te],yp,labels=np.arange(len(labels))).tolist()}
    meta={'labels':labels,'metrics':metrics,'counts':{'train':len(tr),'validation':len(va),'test':len(te)},'group_counts':{k:len(set(g[v])) for k,v in [('train',tr),('validation',va),('test',te)]},'grouping':'manifest groups' if args.manifest else 'source file only; session leakage possible','sample_rate':16000,'window_samples':8000}
    (args.out/'manifest.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2)); print('Training complete. Run python server.py')
if __name__=='__main__': main()
