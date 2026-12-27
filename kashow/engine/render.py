import io, wave
import numpy as np
from ..config import SR, ROOT
from ..utau.voicebank import load_bank, search
from ..utau.phoneme import phon
from ..utau.timing import arrange
from .decoder import decode
from .avt.anchor import build

def add_vc(db, notes):
    """CVVC音源: ラベルに「母音 子音」があれば、次の子音の前に自動で挿入する"""
    by_alias = {e["alias"]:e for e in db["entries"]}
    out = []
    for k,n in enumerate(notes):
        nx = notes[k+1] if k+1 < len(notes) else None
        if n["num"] is not None and nx and nx["num"] is not None:
            v = phon(n["lyric"])[1].replace("N","n"); c = phon(nx["lyric"])[0]
            vc = f"{v} {c}"
            if c and vc in by_alias and f"{v} {nx['lyric']}" not in by_alias and " " not in nx["lyric"]:
                cv = by_alias.get(nx["lyric"])
                d = min(n["dur"]/2, max(cv["pre"]/1000 if cv else .08, .06))
                out += [dict(n, dur=n["dur"]-d), dict(lyric=vc, num=n["num"], dur=d, vol=n["vol"])]
                continue
        out.append(n)
    return out

def refine(name, mel, cons, vow, join):
    path = ROOT/name/"trajectory3.pt"
    if not path.exists(): return mel, False
    import torch
    from .avt.model import Trajectory
    model = Trajectory().eval(); model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    with torch.no_grad():
        out = model(*(torch.from_numpy(a)[None] for a in (mel,cons,vow,join)))
    return out[0].numpy(), True

def synth(name, notes, vibrato=15, use_refine=True, clean=True):
    if not notes or all(n["num"] is None for n in notes): raise ValueError("歌う音符がありません")
    db,seg = load_bank(name)
    if "pre" not in db["entries"][0]: raise ValueError("旧版のデータです。読み込み直してください")
    units,total,warnings = arrange(db, add_vc(db,notes), search, phon)
    mel,f0,lead,cons,vow,join = build(units,total,seg,notes,vibrato,clean)
    refined = False
    if use_refine: mel,refined = refine(name,mel,cons,vow,join)
    y = np.nan_to_num(decode(mel,f0))
    # 無音区間にボコーダーが出す雑音を消す(前後は約12msでなめらかに)
    gate = (mel.max(1) > -8.5).astype(float)
    gate = np.convolve(np.maximum(gate, np.r_[gate[1:],0]), np.ones(3)/3, "same")
    y *= np.interp(np.arange(len(y))/len(y)*len(gate), np.arange(len(gate))+.5, gate); y *= min(1., .97/(np.abs(y).max()+1e-9))
    buf = io.BytesIO()
    with wave.open(buf,"wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y*32767).astype("<i2").tobytes())
    (ROOT/name/"output.wav").write_bytes(buf.getvalue())
    used = [dict(alias=u["e"]["alias"], start=u["start"]+lead, on=u["on"]+lead) for u in units]
    return dict(warnings=warnings[:20], seconds=len(y)/SR, lead=lead, refined=refined, units=used)
