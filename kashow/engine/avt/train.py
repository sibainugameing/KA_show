import time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from ...config import SR, HOP, CROP, ROOT
from ...utau.phoneme import CONS, VOWS
from ...utau.voicebank import load_bank
from .model import AVT, DEV, extras, smooth, stft

def make_batch(db, seg, rng, size=8):
    B = {k:[] for k in "cvaemfw"}
    for i in rng.integers(0,len(db["entries"]),size):
        e = db["entries"][i]; mel = seg[f"m{i}"]; T = len(mel); b = e["bound"]
        s = int(rng.integers(0,max(1,T-CROP+1))) if rng.random()<.5 else 0
        t = np.arange(s,s+CROP); ok = t<T; k = np.minimum(t,T-1)
        isv = (t>=b).astype(np.float32); f0 = np.where(ok,seg[f"f{i}"][k],0)
        pos = np.minimum(np.where(t>=b,t-b,t)*HOP/SR,1.)
        B["c"].append(np.where(t<b,CONS.index(e["c"]),0)); B["v"].append(np.where(ok,VOWS.index(e["v"]),0))
        B["a"].append(np.repeat(seg[f"a{i}"][:,None],CROP,1))
        B["e"].append(extras(f0,pos,isv,1.))
        B["m"].append(np.where(ok[:,None],mel[k],(np.log(1e-5)+5)/3).T)
        B["f"].append(f0)
        x = seg[f"x{i}"][s*HOP:s*HOP+(CROP-1)*HOP]; B["w"].append(np.pad(x,(0,(CROP-1)*HOP-len(x))))
    return {k:torch.from_numpy(np.stack(v)).to(DEV) for k,v in B.items()}

def mrstft(a,b):
    loss = 0
    for n in (512,1024,2048):
        A,C = stft(a,n,n//4).abs()+1e-5, stft(b,n,n//4).abs()+1e-5
        loss = loss + (A-C).norm()/C.norm().clamp(min=1) + (A.log()-C.log()).abs().mean()
    return loss/3

def train(name, steps, log, base=None):
    """base に別音源のモデル名を渡すと、その重みを共通モデルとして音源適応する"""
    db, seg = load_bank(name); torch.manual_seed(0); rng = np.random.default_rng(0)
    m = AVT().to(DEV); ck = ROOT/name/"model.pt"
    start = ck if ck.exists() else (ROOT/base/"model.pt" if base else None)
    if start: m.load_state_dict(torch.load(start,map_location=DEV,weights_only=True)); log(f"重みを読み込み: {start}")
    opt = torch.optim.AdamW(m.parameters(), 4e-4 if start else 8e-4)
    t0 = time.time()
    for step in range(1,steps+1):
        d = make_batch(db,seg,rng); mel = d["m"].float(); coarse = smooth(mel)
        anc = d["a"].float()
        anc = anc*(torch.rand(len(anc),1,1,device=DEV)>.1)  # Anchor dropout
        cond = m.cond(d["c"].long(),d["v"].long(),anc,d["e"])
        noise = torch.randn_like(mel); t = torch.rand(len(mel),1,1,device=DEV)
        xt = (1-t)*noise+t*coarse
        pred = m.traj(torch.cat([xt,cond,t.expand(-1,1,CROP)],1)); target = coarse-noise
        flow = F.mse_loss(pred,target)
        trajectory = F.l1_loss(pred.diff(dim=2),target.diff(dim=2))
        fine = F.l1_loss(coarse+m.detail(torch.cat([coarse,cond],1)), mel)
        wav = m.decode(mel+torch.randn_like(mel)*.05, d["f"].float())
        audio = mrstft(wav,d["w"].float())
        loss = flow+.1*trajectory+fine+audio
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
        if step%25==0 or step in (1,steps):
            log(f"学習 {step}/{steps}  flow {flow.item():.3f}  音響 {fine.item():.3f}  波形 {audio.item():.3f}  {time.time()-t0:.0f}秒", step/steps)
        if step%200==0 or step==steps: torch.save(m.state_dict(),ck)

