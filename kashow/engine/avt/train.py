"""oto.ini のラベルから教師データを作る。
入力=ラベル位置で機械的につないだ特徴 / 正解=実際の録音(連続音なら本物の母音→子音の移り変わり)"""
import numpy as np, torch
from ...config import SR, HOP, ROOT
from ...utau.phoneme import CONS, VOWS
from ...utau.voicebank import load_bank
from ..decoder import mel_at
from .anchor import gain_of
from .model import Trajectory

CROP = 96

def make_pairs(db, seg, rng):
    E = db["entries"]; mags = []
    for i,e in enumerate(E):
        x = seg[f"x{i}"]
        mags.append(mel_at(x, np.arange(0,len(x),HOP))*gain_of(e,x))
    frame = lambda ms: int(max(ms,0)*SR/1000/HOP)
    pairs = []
    for i,e in enumerate(E):
        target = mags[i]; T = len(target); pre = min(frame(e["pre"]), T-1)
        ovl = max(frame(e["overlap"]),2)
        head = e["alias"].split()[0] if " " in e["alias"] else ""
        prev = {"n":"N"}.get(head,head)                # 連続音の直前母音
        donors = [k for k,d in enumerate(E) if k!=i and d["v"]==prev] or [k for k in range(len(E)) if k!=i and E[k]["v"] in VOWS[1:]]
        same = [k for k,d in enumerate(E) if k!=i and d["c"]==e["c"] and d["v"]==e["v"] and " " not in d["alias"].lstrip("- ")]
        if not donors or head == "-": continue       # 出だしの録音には補正を使わない
        d = int(rng.choice(donors)); vowel = mags[d][min(frame(E[d]["fixed"]),len(mags[d])-1):]
        body = target.copy()
        if same:                                       # 単独音を先行発声の位置で重ねる
            k = int(rng.choice(same)); shift = frame(E[k]["pre"])-pre
            body = mags[k][np.clip(np.arange(T)+shift,0,len(mags[k])-1)]
        start = max(pre-ovl,0) if prev else 0
        w = np.clip((np.arange(T)-start)/ovl,0,1)[:,None]
        mixed = (vowel[np.arange(T)%len(vowel)]*(1-w)+body*w).astype(np.float32)
        t = np.arange(T)
        join = np.clip((pre+frame(60)-t)/max(frame(40),1),0,1).astype(np.float32)
        log = lambda m: np.log(np.maximum(m,1e-5)).astype(np.float32)
        pairs.append((log(mixed), log(target), np.where(t<pre,CONS.index(e["c"]),0), np.where(t>=pre,VOWS.index(e["v"]),0), join))
    return pairs

def crop(p, start):
    out = []
    for k,a in enumerate(p):
        a = a[start:start+CROP]; n = CROP-len(a)
        fill = np.log(1e-5) if k < 2 else 0
        out.append(np.pad(a, [(0,n)]+[(0,0)]*(a.ndim-1), constant_values=fill))
    return out

def error(model, batch):
    x,y,c,v,j = (torch.from_numpy(np.stack(a)) for a in zip(*batch))
    device = next(model.parameters()).device
    x,y,c,v,j = (a.to(device) for a in (x,y,c.long(),v.long(),j))
    return ((model(x,c,v,j)-y).abs().mean(-1)*j).sum()/j.sum().clamp(min=1)

def train(name, steps, log):
    db,seg = load_bank(name); rng = np.random.default_rng(0); torch.manual_seed(0)
    log("ラベルから教師データを作成中")
    pairs = make_pairs(db,seg,rng)
    if len(pairs) < 8: raise ValueError("学習には8件以上のラベル付き録音が必要です（学習なしでも生成はできます）")
    order = rng.permutation(len(pairs)); hold = max(2,len(pairs)//10)
    val = [crop(pairs[i],0) for i in order[:hold][:64]]; data = [pairs[i] for i in order[hold:]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Trajectory().to(device); opt = torch.optim.AdamW(model.parameters(), 5e-4)
    with torch.no_grad(): base = best = float(error(model,val))
    path = ROOT/name/"trajectory3.pt"; new = path.with_suffix(".new"); new.unlink(missing_ok=True)
    log(f"補正なしの誤差 {base:.3f}（これを下回った場合だけ補正を採用）")
    for step in range(1,steps+1):
        batch = []
        for i in rng.integers(0,len(data),12):
            p = data[i]; batch.append(crop(p, int(rng.integers(0,max(1,int((p[4]>0).sum())//3+1)))))
        loss = error(model,batch); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        if step%100==0 or step==steps:
            with torch.no_grad(): now = float(error(model,val))
            if now < best: best = now; torch.save(model.state_dict(), new)
            log(f"学習 {step}/{steps}　検証誤差 {now:.3f}（最良 {best:.3f} / 補正なし {base:.3f}）", step/steps)
    if new.exists():
        if path.exists(): path.replace(path.with_suffix(".bak"))
        new.replace(path); log("補正モデルを保存しました（以前のモデルは .bak に残しています）")
    else: log("改善しなかったため、以前の状態のまま変更していません")
