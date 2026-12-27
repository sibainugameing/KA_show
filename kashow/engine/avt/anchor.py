"""Voice Anchor 軌跡: oto.ini のラベル(固定範囲・先行発声・オーバーラップ)どおりに録音の特徴を配置"""
import numpy as np
from ...config import SR, HOP
from ...utau.phoneme import CONS, VOWS
from ...utau.timing import phrase_f0
from ..decoder import mel_at

def gain_of(entry, x):
    """録音内の大きい部分(上位10%)を基準に揃える。無音の多い録音を過剰に増幅しない"""
    n = len(x)//HOP
    if n < 1: return 1.
    rms = np.sqrt(np.mean(x[:n*HOP].reshape(n,HOP)**2, axis=1))
    return float(min(.14/(np.percentile(rms,90)+1e-6), 6.))

def denoise(mag, x):
    """録音の静かな区間から背景ノイズを推定して引く(静かな区間が無ければ何もしない)"""
    n = len(x)//HOP
    if n < 8: return mag
    rms = np.sqrt(np.mean(x[:n*HOP].reshape(n,HOP)**2, axis=1))
    quiet = np.where((rms < rms.max()*.06) & (rms > 1e-6))[0]
    if len(quiet) < 3: return mag
    noise = np.median(mel_at(x, quiet*HOP+HOP//2), axis=0)
    return np.maximum(mag-1.5*noise, mag*.08)

def source_position(u, tau, length):
    """固定範囲は伸ばさない。固定範囲より後だけを、足りない分だけ引き伸ばす"""
    fixed = min(max(u["e"]["fixed"]/1000,0), max(length-.02,0))
    speed = u["speed"]; head = max(fixed-u["stp"],0)/speed
    tail = max(length-.025, fixed+.005)
    rate = min(1., (tail-fixed)/max(u["end"]-u["start"]-head,.005))
    return np.where(tau < head, u["stp"]+tau*speed, fixed+(tau-head)*rate)

def build(units, total, seg, notes, vibrato, clean=True):
    lead = max([0.]+[-u["start"] for u in units])
    frames = int((total+lead+.1)*SR/HOP)+1
    times = (np.arange(frames)*HOP+HOP/2)/SR-lead
    mag = np.zeros((frames,128), np.float32)
    cons, vow = np.zeros(frames,np.int64), np.zeros(frames,np.int64); join = np.zeros(frames,np.float32)
    previous_end = -1e9
    for u in units:
        joined = previous_end >= u["start"]-.001; previous_end = u["end"]
        x = seg[f"x{u['i']}"]
        sel = np.where((times >= u["start"]) & (times < u["end"]))[0]
        if not len(sel): continue
        t = times[sel]; tau = t-u["start"]
        env = np.minimum(np.clip(tau/max(u["ovl"],.005),0,1), np.clip((u["end"]-t)/u["fade_out"],0,1))
        pos = source_position(u, tau, len(x)/SR)*SR
        part = mel_at(x,pos)
        if clean: part = denoise(part, x)
        if not joined: env = env*np.clip(tau/.015,0,1)   # フレーズの出だしは必ずなめらかに
        mag[sel] += part*(gain_of(u["e"],x)*u["vol"]*env)[:,None]
        c = CONS.index(u["c"]); before = t < u["on"]
        cons[sel[before]] = c; vow[sel[~before]] = VOWS.index(u["v"])
        # 接続部: 発音の開始から先行発声の直後まで(ここだけをニューラル補正する)
        if joined: join[sel] = np.maximum(join[sel], np.clip((u["on"]+.06-t)/.04,0,1))
    mel = np.log(np.maximum(mag,1e-5))
    return mel, phrase_f0(notes,times,vibrato).astype(np.float32), lead, cons, vow, join
