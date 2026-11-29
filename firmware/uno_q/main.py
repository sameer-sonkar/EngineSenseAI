"""UNO Q Linux side: USB microphone -> DSP -> STM32 inference via Bridge.
Copy root features.py and labels.json next to this file. Install numpy/scipy/soundfile.
"""
import json,time,subprocess,io
from pathlib import Path
from arduino.app_utils import Bridge
from features import load_audio,extract,WINDOW
import numpy as np
labels=json.loads(Path(__file__).with_name('labels.json').read_text())
# Set to actual ALSA capture device, as listed by arecord -l.
DEVICE='default'
for _ in range(20):
    try:
        if Bridge.call('acoustic_status')==1: break
    except Exception as exc: print('Waiting for matching MCU sketch:',exc)
    time.sleep(.5)
else: raise RuntimeError('No matching acoustic_status RPC. Upload/start the MCU sketch first.')
last=-1; streak=0
while True:
    # ALSA records one second at a time; each half is independently classified.
    try:
        wav=subprocess.check_output(['arecord','-q','-D',DEVICE,'-t','wav','-f','S16_LE','-c','1','-r','16000','-d','1'],timeout=5)
        a=load_audio(io.BytesIO(wav))
        for i in range(0,len(a)-WINDOW+1,WINDOW):
            w=a[i:i+WINDOW]
            if np.std(w)<1e-5 or np.mean(np.abs(w)>=.999)>.05: last=-1;streak=0;print('Unknown: audio quality');continue
            f=extract(w)['fft'];Bridge.call('acoustic_reset')
            for n,v in enumerate(f,1):
                if Bridge.call('acoustic_feature',float(v))!=n: raise RuntimeError('Feature transfer mismatch')
            result=Bridge.call('acoustic_predict'); k,p=result.split(',');k=int(k);p=float(p)
            if p<.65: last=-1;streak=0
            elif k==last: streak+=1
            else: last=k;streak=1
            print(labels[k] if streak>=3 else 'Unknown / collecting evidence',p,flush=True)
    except Exception as e: last=-1;streak=0;print('No diagnosis:',e,flush=True);time.sleep(1)
