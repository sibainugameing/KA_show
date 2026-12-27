"""Voice Anchor 軌跡: oto.ini のラベル(固定範囲・先行発声・オーバーラップ)どおりに録音の特徴を配置"""
import numpy as np
from ...config import SR, HOP
from ...utau.phoneme import CONS, VOWS
from ...utau.timing import phrase_f0
from ..decoder import mel_at

def gain_of(entry, x):
    """固定範囲より後(母音)の音量を揃える。子音と母音の比は録音のまま"""
    body = x[int(max(entry["fixed"],0)*SR/1000):]
    if len(body) < HOP: body = x
    return .12/(np.sqrt(np.mean(body**2))+1e-6)

def source_position(u, tau, length):
    """固定範囲は伸ばさない。固定範囲より後だけを、足りない分だけ引き伸ばす"""
    fixed = min(max(u["e"]["fixed"]/1000,0), max(length-.02,0))
    speed = u["speed"]; head = max(fixed-u["stp"],0)/speed
    tail = max(length-.025, fixed+.005)
    rate = min(1., (tail-fixed)/max(u["end"]-u["start"]-head,.005))
    return np.where(tau < head, u["stp"]+tau*speed, fixed+(tau-head)*rate)

def build(units, total, seg, notes, vibrato):
    lead = max([0.]+[-u["start"] for u in units])
    frames = int((total+lead+.1)*SR/HOP)+1
    times = (np.arange(frames)*HOP+HOP/2)/SR-lead
    mag = np.zeros((frames,128), np.float32)
    cons, vow = np.zeros(frames,np.int64), np.zeros(frames,np.int64); join = np.zeros(frames,np.float32)
    for u in units:
        x = seg[f"x{u['i']}"]
        sel = np.where((times >= u["start"]) & (times < u["end"]))[0]
        if not len(sel): continue
        t = times[sel]; tau = t-u["start"]
        env = np.minimum(np.clip(tau/max(u["ovl"],.005),0,1), np.clip((u["end"]-t)/u["fade_out"],0,1))
        pos = source_position(u, tau, len(x)/SR)*SR
        mag[sel] += mel_at(x,pos)*(gain_of(u["e"],x)*u["vol"]*env)[:,None]
        c = CONS.index(u["c"]); before = t < u["on"]
        cons[sel[before]] = c; vow[sel[~before]] = VOWS.index(u["v"])
        # 接続部: 発音の開始から先行発声の直後まで(ここだけをニューラル補正する)
        join[sel] = np.maximum(join[sel], np.clip((u["on"]+.06-t)/.04,0,1))
    mel = np.log(np.maximum(mag,1e-5))
    return mel, phrase_f0(notes,times,vibrato).astype(np.float32), lead, cons, vow, join
