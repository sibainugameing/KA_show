"""標準エンジン: 録音のメルスペクトル軌跡 → 学習済み PC-NSF-HiFiGAN で波形を一括生成"""
import os
from pathlib import Path
import numpy as np
from ..config import SR, NFFT, HOP, ROOT
from ..utau.timing import phrase_f0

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

def source_position(u, tau):
    """出力内の経過秒 → 録音内の秒。固定範囲は子音速度のまま、母音は足りない分だけ伸ばす"""
    x_len = u["length"]
    fixed = min(max(u["e"]["fixed"]/1000, 0), max(x_len-.02, 0))
    speed = u["speed"]; head = max(fixed-u["stp"], 0)/speed
    tail = max(x_len-.025, fixed+.005)        # 末尾の無音混じりを避ける
    need = max(u["end"]-u["start"]-head, .005)
    rate = min(1., (tail-fixed)/need)
    return np.where(tau < head, u["stp"]+tau*speed, fixed+(tau-head)*rate), fixed

def build(units, total, seg, notes, vibrato):
    lead = max([0.]+[-u["start"] for u in units])
    frames = int((total+lead+.1)*SR/HOP)+1
    times = (np.arange(frames)*HOP+HOP/2)/SR-lead
    total_mag = np.zeros((frames,128), np.float32)
    for u in units:
        x = seg[f"x{u['i']}"]; u["length"] = len(x)/SR
        sel = np.where((times >= u["start"]) & (times < u["end"]))[0]
        if not len(sel): continue
        tau = times[sel]-u["start"]
        src, fixed = source_position(u, tau)
        body = x[int(fixed*SR):]
        gain = .12/(np.sqrt(np.mean(body**2))+1e-6) if len(body) else 1.
        env = np.minimum(np.clip(tau/max(u["ovl"],.005),0,1), np.clip((u["end"]-times[sel])/u["fade_out"],0,1))
        total_mag[sel] += mel_at(x, src*SR)*(gain*u["vol"]*env)[:,None]
    mel = np.log(np.maximum(total_mag, 1e-5))
    return mel, phrase_f0(notes, times, vibrato).astype(np.float32), lead

def render(units, total, seg, notes, vibrato, bright_db):
    global _session
    import onnxruntime as ort
    if _session is None:
        _session = ort.InferenceSession(str(find_model()), providers=ort.get_available_providers())
    mel, f0, lead = build(units, total, seg, notes, vibrato)
    centers = np.linspace(0, 1, 128)
    mel = mel+(bright_db*.115*np.clip((centers-.6)/.3,0,1)).astype(np.float32)
    y = _session.run(None, {"mel":mel[None].astype(np.float32), "f0":f0[None]})[0][0]
    return y.astype(np.float64), lead
