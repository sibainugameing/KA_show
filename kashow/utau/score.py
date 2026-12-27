"""テキスト楽譜 / UST / USTX (OpenUtau) の読み込み。歌詞 "+" は前の音の継続"""
import re, yaml
from .notes import midi, note_name

def parse_score(text, tempo):
    notes = []
    for no,line in enumerate(text.splitlines(),1):
        q = line.split()
        if not q or q[0].startswith("//"): continue
        try:
            beats = float(q[2]); vol = float(q[3])/100 if len(q)>3 else 1.
            if not 0 < beats <= 64: raise ValueError
            rest = q[0] in ("R","r","っ")
            notes.append((q[0], None if rest else midi(q[1]), beats*60/tempo, min(max(vol,0),2)))
        except (IndexError, ValueError): raise ValueError(f"{no}行目は「歌詞 音名 拍 [強さ]」で書いてください: {line}")
    if not notes or sum(n[2] for n in notes) > 180: raise ValueError("楽譜は空でなく180秒以内にしてください")
    return notes

def parse_ust(raw):
    try: text = raw.decode("utf-8-sig")
    except UnicodeDecodeError: text = raw.decode("cp932","replace")
    tempo, out = 120., []
    m = re.search(r"^Tempo=([\d.,]+)",text,re.M)
    if m: tempo = float(m[1].replace(",","."))
    for block in re.split(r"\[#\d{4}\]",text)[1:]:
        kv = dict(l.split("=",1) for l in block.splitlines() if "=" in l)
        ly = (kv.get("Lyric","R").split() or ["R"])[-1]
        beats = float(kv.get("Length",480))/480*tempo/float((kv.get("Tempo") or str(tempo)).replace(",","."))
        out.append(f"{ly} {note_name(int(kv.get('NoteNum',60)))} {beats:g} {float(kv.get('Intensity') or 100):g}")
    return dict(score="\n".join(out), tempo=tempo)

def parse_ustx(raw):
    d = yaml.safe_load(raw.decode("utf-8-sig"))
    tempos = d.get("tempos") or [{"position":0,"bpm":d.get("bpm",120)}]
    tempo = float(tempos[0]["bpm"]); res = d.get("resolution",480)
    parts = d.get("voice_parts") or []
    if not parts: raise ValueError("USTXに歌唱パートがありません")
    part = min(parts, key=lambda p: p.get("track_no",0))
    def seconds(tick):
        s = 0.
        for i,t in enumerate(tempos):
            end = tempos[i+1]["position"] if i+1 < len(tempos) else 1e12
            s += max(0, min(tick,end)-t["position"])/res*60/t["bpm"]
        return s
    out, pos = [], 0
    def add(ly, tone, a, b): out.append(f"{ly} {note_name(tone)} {(seconds(b)-seconds(a))*tempo/60:.6g}")
    for n in sorted(part["notes"], key=lambda n: n["position"]):
        a = part.get("position",0)+n["position"]; b = a+n["duration"]
        if a > pos: add("R", 60, pos, a)
        a = max(a,pos)
        if b <= a: continue
        ly = (str(n.get("lyric","a")).split() or ["a"])[-1]
        add("+" if ly.startswith("+") else ly, n["tone"], a, b); pos = b
    return dict(score="\n".join(out), tempo=tempo)
