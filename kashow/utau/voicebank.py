"""UTAU / OpenUtau 音源の読み込みとエイリアス検索"""
import json, re, zipfile
from pathlib import Path
import numpy as np, yaml
from ..config import SR, NFFT, HOP, ROOT
from ..dsp.audio import read_wav, f0_track, logmel
from .phoneme import phon
from .notes import note_name, midi

def read_text(p, encoding=None):
    raw = p.read_bytes()
    for enc in (encoding, "utf-8-sig", "cp932"):
        if not enc: continue
        try: return raw.decode(enc.replace("shift_jis","cp932"))
        except (UnicodeError, LookupError): pass
    return raw.decode("cp932","replace")

def apply_subbanks(subbanks, prefix):
    """character.yaml の subbanks(標準の声色)を音階ごとの接頭辞/接尾辞に展開"""
    for sb in subbanks:
        if sb.get("color"): continue
        for r in sb.get("tone_ranges") or []:
            lo, _, hi = str(r).partition("-")
            for n in range(midi(lo), midi(hi or lo)+1):
                prefix[note_name(n)] = (sb.get("prefix") or "", sb.get("suffix") or "")

def scan_singers(folder):
    """OpenUtau の Singers フォルダ内の音源(character.txt があるもの)を列挙"""
    root = Path(folder).expanduser()
    if not root.is_dir(): raise ValueError(f"フォルダがありません: {root}")
    return sorted(str(p.parent) for p in root.rglob("character.txt"))

def unzip(src, dst):
    with zipfile.ZipFile(src) as z:
        if sum(i.file_size for i in z.infolist()) > 4e9: raise ValueError("ZIPが大きすぎます")
        for i in z.infolist():
            name = i.filename
            if not i.flag_bits & 0x800:
                try: name = name.encode("cp437").decode("cp932")
                except UnicodeError: pass
            out = (dst/name.replace("\\","/")).resolve()
            if dst.resolve() not in out.parents or i.is_dir(): continue
            out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(z.read(i))

def import_bank(src, name, log):
    src = Path(src).expanduser(); d = ROOT/name; d.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".zip":
        unzip(src, d/"source"); src = d/"source"
    if not src.is_dir(): raise ValueError(f"音源フォルダがありません: {src}")
    files = {p.resolve():p for p in src.rglob("*") if p.is_file()}.values()
    prefix, title = {}, name
    for p in files:
        if p.name.lower() == "prefix.map":
            for line in read_text(p).splitlines():
                q = line.split("\t")
                if len(q) >= 2: prefix[q[0]] = (q[1], q[2] if len(q)>2 else "")
        if p.name.lower() == "character.txt":
            m = re.search(r"^name\s*[=:](.+)$", read_text(p), re.M)
            if m: title = m[1].strip()
    yml = next((p for p in files if p.name.lower()=="character.yaml"), None)
    encoding = None
    if yml:
        cfg = yaml.safe_load(read_text(yml)) or {}
        encoding = cfg.get("text_file_encoding")
        apply_subbanks(cfg.get("subbanks") or [], prefix)
    entries, segs, cache, bad = [], {}, {}, []
    otos = [p for p in files if p.name.lower()=="oto.ini"]
    if not otos: raise ValueError("oto.ini が見つかりません")
    for oto in otos:
        for line in read_text(oto, encoding).splitlines():
            if "=" not in line: continue
            fn, rest = line.split("=",1); q = (rest.split(",")+[""]*6)[:6]
            try:
                wav = oto.parent/fn
                off,fix,cut,pre,ovl = (float(v or 0) for v in q[1:])
                if wav not in cache:
                    x = read_wav(wav); cache[wav] = (x, f0_track(x)); log(f"解析: {fn}")
                x, f0 = cache[wav]
                a = int(off*SR/1000)
                b = a+int(-cut*SR/1000) if cut<0 else len(x)-int(cut*SR/1000)
                seg = x[max(a,0):min(b,len(x))]
                if len(seg) < NFFT: raise ValueError("区間が短すぎます")
                mel = logmel(seg); T = len(mel)
                i0 = max(a,0)//HOP; f = np.pad(f0[i0:i0+T],(0,max(0,T-len(f0[i0:i0+T]))))
                alias = q[0].strip() or Path(fn).stem
                c,v = phon(alias)
                bound = min(T-1, max(0, int((pre if pre>0 else fix)*SR/1000/HOP)))
                voiced = f[f>0]; hz = float(np.median(voiced)) if len(voiced) else 0.
                va = mel[bound:]; co = mel[:max(bound,1)]
                key = str(len(entries))
                segs["x"+key], segs["m"+key], segs["f"+key] = seg, mel, f
                entries.append(dict(alias=alias,c=c,v=v,bound=bound,f0=hz,file=str(wav),
                    sub=oto.parent.name, offset=off, pre=pre, fixed=fix, overlap=ovl,
                    conf=round(float(np.mean(f[bound:]>0)),3), clip=float(np.mean(np.abs(seg)>.999)),
                    peak=float(np.abs(seg).max())))
                segs["a"+key] = np.concatenate([va.mean(0),co.mean(0)]).astype(np.float32)
            except Exception as e: bad.append(f"{fn}: {e}")
    if not entries: raise ValueError("使える録音がありません: "+"; ".join(bad[:3]))
    np.savez_compressed(d/"segments.npz", **segs)
    meta = dict(title=title, prefix=prefix, entries=entries, errors=bad)
    (d/"db.json").write_text(json.dumps(meta,ensure_ascii=False),encoding="utf-8")
    log(f"Voice Anchor DB: {len(entries)}件 / 読み込み失敗 {len(bad)}件")

def load_bank(name):
    d = ROOT/name
    db = json.loads((d/"db.json").read_text(encoding="utf-8"))
    for e in db["entries"]: e["c"], e["v"] = phon(e["alias"])   # 古いデータにも新しい音素定義を使う
    return db, dict(np.load(d/"segments.npz"))

def search(db, lyric, prev, num):
    """(anchor番号, 信頼度)。prefix.map → VCV → 単独音 → 近い音素の順"""
    pre,suf = db["prefix"].get(note_name(num),("",""))
    E = db["entries"]; c,v = phon(lyric)
    for conf,cands in ((1.,[f"{prev} {lyric}"]),(.95,[f"- {lyric}",lyric])):
        for a in cands:
            for al in (pre+a+suf, a):
                hit = [i for i,e in enumerate(E) if e["alias"]==al]
                if hit: return hit[0],conf
    hz = 440*2**((num-69)/12)
    cost = lambda i: (E[i]["v"]!=v)*10+(E[i]["c"]!=c)*3+abs(np.log2((E[i]["f0"] or hz)/hz))+(1-E[i]["conf"])
    i = min(range(len(E)),key=cost)
    return i, .5 if E[i]["v"]==v else .2

