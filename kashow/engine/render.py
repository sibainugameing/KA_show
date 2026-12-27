import io, wave
import numpy as np
from ..config import SR, ROOT
from ..utau.voicebank import load_bank, search
from ..utau.phoneme import phon
from ..utau.score import parse_score
from ..utau.timing import arrange

def synth(name, score, tempo, engine="nsf", vibrato=20, attack=3, bright=2, anchor=True, notes=None):
    db, seg = load_bank(name)
    if db["entries"] and "pre" not in db["entries"][0]: raise ValueError("旧版のデータです。新しいプロジェクト名で読み込み直してください")
    if not notes:
        notes = [dict(lyric=l, num=n, dur=d, vol=v) for l,n,d,v in parse_score(score,tempo)]
    units, total, warnings = arrange(db, notes, search, phon)
    if not units: raise ValueError("歌う音符がありません")
    if engine == "nsf":
        from .nsf import render
        y, lead = render(units, total, seg, notes, vibrato, bright)
    elif engine == "avt":
        from .avt.infer import render
        y, lead = render(name, units, total, seg, vibrato, anchor)
    else:
        from .world import render
        y, lead = render(units, total, seg, vibrato, attack, bright)
    y *= min(1., .97/(np.abs(y).max()+1e-9))
    buf = io.BytesIO()
    with wave.open(buf,"wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y*32767).astype("<i2").tobytes())
    (ROOT/name/"output.wav").write_bytes(buf.getvalue())
    return dict(warnings=warnings[:30], seconds=len(y)/SR, lead=lead)
