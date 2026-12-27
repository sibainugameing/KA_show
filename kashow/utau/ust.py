"""UST を情報を落とさず読み込む(テンポ継続・完全な歌詞・Mode2ピッチ・ビブラート・個別タイミング)"""
import re
from .notes import note_name

def _num(s, default=None):
    try: return float(str(s).strip().replace(",", "."))
    except ValueError: return default

def _list(s): return [_num(v, 0.) for v in s.split(",")] if s else []

def parse_ust(raw):
    try: text = raw.decode("utf-8-sig")
    except UnicodeDecodeError: text = raw.decode("cp932", "replace")
    parts = re.split(r"^\[#([^\]]+)\]\s*$", text, flags=re.M)
    tempo, notes, preview = 120., [], []
    for tag, body in zip(parts[1::2], parts[2::2]):
        kv = dict(l.split("=",1) for l in body.splitlines() if "=" in l)
        tempo = _num(kv.get("Tempo"), tempo) or tempo   # テンポは次の指定まで有効
        if not tag.isdigit(): continue
        lyric = kv.get("Lyric","R").strip() or "R"
        rest = lyric in ("R","r")
        num = None if rest else int(_num(kv.get("NoteNum"), 60))
        dur = _num(kv.get("Length"), 480)/480*60/tempo
        n = dict(lyric=lyric, num=num, dur=dur, vol=min(max(_num(kv.get("Intensity"),100.),0),200)/100)
        for key, name in (("PreUtterance","pre"),("VoiceOverlap","ovl")):
            v = _num(kv.get(key))
            if v is not None: n[name] = v/1000
        n["stp"] = _num(kv.get("StartPoint"), 0.)/1000
        n["vel"] = _num(kv.get("Velocity"), 100.)
        if kv.get("PBW"):
            pbs = re.split(r"[;,]", kv.get("PBS","0"))
            n["bend"] = dict(x=_num(pbs[0],0.)/1000, y=_num(pbs[1],0.)/10 if len(pbs)>1 else 0.,
                w=[v/1000 for v in _list(kv["PBW"])], h=[v/10 for v in _list(kv.get("PBY",""))],
                m=kv.get("PBM","").split(","))
        if kv.get("VBR"): n["vbr"] = (_list(kv["VBR"])+[0]*8)[:8]
        notes.append(n)
        preview.append(f"{lyric.split()[-1]} {note_name(num) if num is not None else '-'} {dur*tempo/60:.6g}")
    if not notes: raise ValueError("USTに音符がありません")
    if sum(n["dur"] for n in notes) > 600: raise ValueError("600秒以内のUSTにしてください")
    return dict(notes=notes, score="\n".join(preview), tempo=tempo)
