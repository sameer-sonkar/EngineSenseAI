"""Shared deterministic feature extraction. No dataset-specific labels."""
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy.fft import dct
from math import gcd
SR=16000; WINDOW=8000; FFT=1024; HOP=512; BANDS=32; IMAGE=48
# Edges are integer positive frequency bins; fine spacing at low frequencies.
EDGES=np.array([1,2,3,4,5,6,7,8,9,10,12,14,16,19,22,26,30,35,41,48,56,65,76,88,102,119,138,160,186,216,251,292,513])
HANN=np.hanning(FFT).astype(np.float32)

def load_audio(source):
    a,sr=sf.read(source,dtype='float32',always_2d=True)
    a=a.mean(axis=1)
    if not np.isfinite(a).all(): raise ValueError('Nonfinite audio samples')
    if sr!=SR:
        g=gcd(sr,SR); a=resample_poly(a,SR//g,sr//g).astype(np.float32)
    return a

def windows(a,limit=None):
    if len(a)<WINDOW: raise ValueError('Recording must be at least 0.5 seconds')
    starts=np.arange(0,len(a)-WINDOW+1,WINDOW)
    if limit and len(starts)>limit: starts=starts[np.linspace(0,len(starts)-1,limit,dtype=int)]
    return [a[s:s+WINDOW] for s in starts]

def spectra(a):
    a=np.asarray(a,dtype=np.float32); a=a-a.mean(); peak=np.max(np.abs(a))
    a=a/max(float(peak),1e-8)
    frames=np.lib.stride_tricks.sliding_window_view(a,FFT)[::HOP]*HANN
    p=np.abs(np.fft.rfft(frames,axis=1))**2/FFT**2
    return a,p

def melbank():
    hz=np.arange(FFT//2+1)*SR/FFT
    mel=lambda f:2595*np.log10(1+f/700)
    inv=lambda m:700*(10**(m/2595)-1)
    pts=inv(np.linspace(mel(20),mel(SR/2),BANDS+2))
    return np.array([np.maximum(0,np.minimum((hz-l)/(c-l),(r-hz)/(r-c))) for l,c,r in zip(pts[:-2],pts[1:-1],pts[2:])])
MEL=melbank()

def sdp(a):
    # Adapted to 0.5 s: bin spacing 2 Hz; lag 4 = 8 Hz. Mirrored version.
    v=np.abs(np.fft.rfft(a)); v=(v-v.min())/max(float(v.max()-v.min()),1e-12)
    lag=4; r=v[:-lag]; o=v[lag:]*np.pi/6; image=np.zeros((IMAGE,IMAGE),np.float32)
    for base in np.arange(6)*np.pi/3:
        for ang in (base+o,base-o):
            x=np.clip(np.rint((r*np.cos(ang)+1)*(IMAGE-1)/2).astype(int),0,IMAGE-1)
            y=np.clip(np.rint((1-r*np.sin(ang))*(IMAGE-1)/2).astype(int),0,IMAGE-1)
            np.add.at(image,(y,x),1)
    image=np.log1p(image); return image/max(float(image.max()),1e-8)

def extract(a):
    a,p=spectra(a)
    bands=np.stack([np.log(np.mean(p[:,l:r],axis=1)+1e-10) for l,r in zip(EDGES[:-1],EDGES[1:])],axis=1)
    fft=np.r_[bands.mean(0),bands.std(0)].astype(np.float32)
    mel=np.log(p@MEL.T+1e-10)
    mfcc=dct(mel,type=2,norm='ortho',axis=1)[:,:20]
    mfcc=np.r_[mfcc.mean(0),mfcc.std(0)].astype(np.float32)
    # Fixed scaling; no per-recording normalization of the mel image.
    melimg=np.clip((mel.T+23.02585)/23.02585,0,1).astype(np.float32)
    return {'fft':fft,'mfcc':mfcc,'sdp':sdp(a)[None], 'mel':melimg[None]}
