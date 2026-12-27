"""高音質エンジン: WORLD分析合成(UTAUのresamplerと同じ考え方。AIではない)"""
import numpy as np, pyworld as pw
from ..config import SR
from ..utau.timing import pitch_curve

FP = .005

def analyze(x):
    x = x.astype(np.float64)
    f0, t = pw.harvest(x, SR, f0_floor=60, f0_ceil=1100, frame_period=FP*1000)
    return f0, pw.cheaptrick(x, f0, t, SR), pw.d4c(x, f0, t, SR)

def render_unit(u, x, cache, vibrato, attack_db, bright_db):
    if u["i"] not in cache: cache[u["i"]] = analyze(x)
    f0, sp, ap = cache[u["i"]]
    n, length = len(f0), u["end"]-u["start"]
    fixed = min(max(u["e"]["fixed"]/1000,0), (n-2)*FP)
    head = max(fixed-u["stp"], 0)
    tau = np.arange(int(length/FP)+2)*FP
    vow_src, vow_out = max((n-1)*FP-fixed, FP), max(length-head, FP)
    rate = min(1., vow_src/vow_out)   # 足りない時だけ母音を引き伸ばす
    pos = np.where(tau<head, u["stp"]+tau, fixed+(tau-head)*rate)/FP
    pos = np.clip(pos, 0, n-1)
    lo = pos.astype(int); hi = np.minimum(lo+1,n-1); w = (pos-lo)[:,None]
    S = np.exp(np.log(sp[lo]+1e-16)*(1-w)+np.log(sp[hi]+1e-16)*w)
    A = ap[lo]*(1-w)+ap[hi]*w
    # 音量: 母音の音量を揃え、録音のふくらみ(だんだん大きくなる)を平らにする
    energy = sp.sum(1); vowel = energy[int(fixed/FP):]
    ref = np.median(vowel[vowel > vowel.max()*.05]) if len(vowel) else energy.max()
    now = S.sum(1)
    flat = np.clip(ref/(now+1e-16), .3, 4.)
    blend = np.clip((tau-head)/.05, 0, 1)
    S *= (flat**blend)[:,None]
    # アタック強調と明るさ
    boost = attack_db*np.clip(1-(tau-u["pre"]-.03)/.05, 0, 1)
    freq = np.linspace(0, SR/2, S.shape[1])
    shelf = bright_db*np.clip((freq-1800)/2200, 0, 1)
    S *= 10**((boost[:,None]+shelf[None,:])/10)
    hz = pitch_curve(u, u["start"]+tau, vibrato)*(f0[np.rint(pos).astype(int)]>0)
    y = pw.synthesize(np.ascontiguousarray(hz), np.ascontiguousarray(S), np.ascontiguousarray(A), SR, FP*1000)
    # 録音ごとの音量差を揃える(子音と母音の比は保つ)
    body = x[int(fixed*SR):] if len(x) > int(fixed*SR) else x
    y *= .14/(np.sqrt(np.mean(body**2))+1e-6)
    size = int(length*SR)
    y = np.pad(y[:size], (0, max(0,size-len(y))))
    t = np.arange(size)/SR
    env = np.minimum(np.clip(t/max(u["ovl"],.005),0,1), np.clip((length-t)/u["fade_out"],0,1))
    return y*env*u["vol"]

def render(units, total, seg, vibrato, attack_db, bright_db):
    lead = max([0.]+[-u["start"] for u in units])
    out = np.zeros(int((total+lead+.1)*SR)+1); cache = {}
    for u in units:
        y = render_unit(u, seg[f"x{u['i']}"], cache, vibrato, attack_db, bright_db)
        a = int(round((u["start"]+lead)*SR)); y = y[:len(out)-a]; out[a:a+len(y)] += y
    return out, lead
