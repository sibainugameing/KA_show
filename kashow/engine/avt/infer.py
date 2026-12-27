import numpy as np
import torch
from ...config import SR, HOP, NMEL, ROOT
from ...utau.phoneme import CONS, VOWS
from ...utau.timing import pitch_curve
from .model import AVT, DEV, extras, smooth

@torch.no_grad()
def render(name, units, total, seg, vibrato, use_anchor=True):
    ck = ROOT/name/"model.pt"
    if not ck.exists(): raise ValueError("AVTエンジンは先に学習が必要です")
    m = AVT().to(DEV).eval(); m.load_state_dict(torch.load(ck,map_location=DEV,weights_only=True))
    lead = max([0.]+[-u["start"] for u in units]); fr = SR/HOP
    n = int((total+lead+.1)*fr)+1
    c, v = np.zeros(n,int), np.zeros(n,int); anc = np.zeros((160,n),np.float32)
    f0, pos, isv, vol, level = (np.zeros(n) for _ in range(5))
    for u in units:
        a, on, b = (min(n,int(round((t+lead)*fr))) for t in (u["start"],u["on"],u["end"]))
        if not u["c"]: on = a
        c[a:on] = CONS.index(u["c"]); v[a:b] = VOWS.index(u["v"])
        times = np.arange(a,b)/fr-lead; f0[a:b] = pitch_curve(u,times,vibrato)
        if u["c"] in ("k","s","t","h","p","sh","ch","ts","f"): f0[a:on] = 0
        isv[on:b] = 1; vol[a:b] = u["vol"]; level[a:on] = .1*u["vol"]; level[on:b] = .14*u["vol"]
        pos[a:on] = np.arange(on-a)/fr; pos[on:b] = np.arange(b-on)/fr
        anc[:,a:b] = seg[f"a{u['i']}"][:,None]
    f0 = f0.astype(np.float32); pos = np.minimum(pos,1.)
    T = lambda x: torch.from_numpy(x)[None].to(DEV)
    at = smooth(T(anc).mT).mT if use_anchor else torch.zeros_like(T(anc))
    cond = m.cond(T(c),T(v),at,T(extras(f0,pos,isv,vol)))
    torch.manual_seed(0); x = torch.randn(1,NMEL,n,device=DEV)
    for k in range(24):
        x = x+m.traj(torch.cat([x,cond,torch.full((1,1,n),k/24,device=DEV)],1))/24
    y = m.decode(x+m.detail(torch.cat([x,cond],1)),T(f0))[0].cpu().numpy().astype(np.float64)
    # フレーム音量を目標に合わせる(膨らみと弱いアタックを防ぐ)
    rms = np.sqrt(np.convolve(y**2, np.ones(1024)/1024, "same"))[::HOP][:n]
    gain = np.where(level[:len(rms)]>0, np.clip(level[:len(rms)]/(rms+1e-4),0,8), 0)
    y *= np.interp(np.arange(len(y))/HOP, np.arange(len(gain)), gain)
    return np.nan_to_num(y), lead
