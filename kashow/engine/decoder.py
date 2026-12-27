"""Neural Waveform Decoder (PC-NSF-HiFiGAN) とメル解析"""
import os
from pathlib import Path
import numpy as np
from ..config import SR, NFFT, HOP, ROOT

_session = None

def find_model():
    home = Path.home()
    places = [ROOT/"vocoder", home/"Documents/OpenUtau/Dependencies",
              home/"AppData/Roaming/OpenUtau/Dependencies", home/"Library/OpenUtau/Dependencies",
              home/".local/share/OpenUtau/Dependencies"]
    if os.environ.get("KASHOW_VOCODER"): return Path(os.environ["KASHOW_VOCODER"])
    for p in places:
        found = sorted(p.rglob("pc_nsf_hifigan*.onnx")) if p.is_dir() else []
        if found: return found[-1]
    raise ValueError("ボコーダーがありません。先に python get_vocoder.py を実行してください")

def mel_filter(bands=128, fmin=40, fmax=16000):
    """librosa互換(Slaney尺度・面積正規化)"""
    step = np.log(6.4)/27
    to_mel = lambda f: f/(200/3) if f < 1000 else 15+np.log(f/1000)/step
    m = np.linspace(to_mel(fmin), to_mel(fmax), bands+2)
    pts = np.where(m < 15, m*200/3, 1000*np.exp(step*(m-15)))
    f = np.linspace(0, SR/2, NFFT//2+1)
    fb = [np.maximum(0, np.minimum((f-a)/(b-a), (c-f)/(c-b)))*2/(c-a) for a,b,c in zip(pts, pts[1:], pts[2:])]
    return np.array(fb, np.float32)

MEL = mel_filter()

def mel_at(x, positions):
    """録音の任意の位置(サンプル)を直接分析する。補間でぼかさない"""
    pad = np.pad(x.astype(np.float32), NFFT)
    start = np.clip(np.rint(positions).astype(int), 0, len(x)-1)+NFFT//2
    frames = pad[start[:,None]+np.arange(NFFT)]*np.hanning(NFFT+1)[:-1].astype(np.float32)
    return np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)@MEL.T


def decode(mel, f0):
    global _session
    import onnxruntime as ort
    if _session is None:
        _session = ort.InferenceSession(str(find_model()), providers=ort.get_available_providers())
    return _session.run(None, {"mel":mel[None].astype(np.float32), "f0":f0[None]})[0][0].astype(np.float64)
