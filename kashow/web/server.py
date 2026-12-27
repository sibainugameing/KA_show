import json, re, sys, threading, time, traceback, webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from ..config import ROOT
from ..utau.voicebank import import_bank, scan_singers, load_bank
from ..utau.score import parse_ustx, parse_score
from ..utau.ust import parse_ust
from ..engine.render import synth

PAGE = (Path(__file__).parent/"index.html").read_text(encoding="utf-8")

STATE = dict(log=["準備完了"], progress=0, busy=False, wav=None, done=0)
LOCK = threading.Lock()

def log(msg, progress=None):
    STATE["log"] = (STATE["log"]+[msg])[-60:]
    if progress is not None: STATE["progress"] = progress

def safe(name):
    if not re.fullmatch(r"[\w\-]{1,40}",name or ""): raise ValueError("プロジェクト名は文字・数字・_-で40字以内にしてください")
    return name

def job(kind, q):
    try:
        name = safe(q["name"]); log(f"--- {kind} 開始 ---",0)
        if kind=="import":
            if (ROOT/name/"db.json").exists(): raise ValueError("同名のプロジェクトがあります。別の名前にしてください")
            import_bank(q["path"].strip().strip('"'),name,log)
        elif kind=="train":
            from ..engine.avt.train import train
            train(name,max(1,int(q["steps"])),log)
        else:
            r = synth(name,q["notes"],float(q.get("vib",15)),bool(q.get("refine",True)),bool(q.get("clean",True)))
            for w in r["warnings"]: log(w)
            log(f"生成 {r['seconds']:.1f}秒 / 学習済み補正: {'あり' if r['refined'] else 'なし'}")
            STATE["wav"] = name; STATE["done"] = time.time(); STATE["units"] = r["units"]; STATE["lead"] = r["lead"]
        log("完了",1)
    except Exception as e:
        traceback.print_exc(); log(f"エラー: {e}")
    finally: STATE["busy"] = False

class Handler(BaseHTTPRequestHandler):
    def log_message(s,*a): pass
    def send(s, body, typ="application/json", code=200):
        if not isinstance(body,bytes): body = (body if typ.startswith("text") else json.dumps(body,ensure_ascii=False)).encode()
        s.send_response(code); s.send_header("Content-Type",typ+"; charset=utf-8"); s.send_header("Content-Length",str(len(body))); s.end_headers(); s.wfile.write(body)
    def local(s): return s.headers.get("Host","").split(":")[0] in ("127.0.0.1","localhost")
    def do_GET(s):
        u = urlparse(s.path)
        if not s.local(): return s.send({"error":"forbidden"},code=403)
        if u.path=="/": return s.send(PAGE,"text/html")
        if u.path=="/status":
            names = [p.parent.name for p in ROOT.glob("*/db.json")]
            return s.send({**STATE,"names":names})
        if u.path=="/labels":
            n = parse_qs(u.query).get("name",[""])[0]
            if re.fullmatch(r"[\w\-]{1,40}",n) and (ROOT/n/"db.json").exists():
                keys = ("alias","offset","fixed","pre","overlap")
                return s.send({"labels":[{k:e.get(k) for k in keys} for e in load_bank(n)[0]["entries"]]})
        if u.path=="/wav":
            n = parse_qs(u.query).get("name",[""])[0]
            f = ROOT/n/"output.wav"
            if re.fullmatch(r"[\w\-]{1,40}",n) and f.exists(): return s.send(f.read_bytes(),"audio/wav")
        s.send({"error":"not found"},code=404)
    def do_POST(s):
        try:
            # 独自ヘッダー必須: 他サイトからの操作を防ぐ
            if not s.local() or s.headers.get("X-KAshow")!="1": return s.send({"error":"forbidden"},code=403)
            n = int(s.headers.get("Content-Length",0))
            if n > 2e9: raise ValueError("ファイルが大きすぎます")
            body = s.rfile.read(n)
            if s.path=="/ust": return s.send(parse_ust(body))
            if s.path=="/ustx":
                j = parse_ustx(body)
                j["notes"] = [dict(lyric=l,num=n,dur=d,vol=v) for l,n,d,v in parse_score(j["score"],j["tempo"])]
                return s.send(j)
            if s.path=="/scan": return s.send({"list":scan_singers(json.loads(body)["path"])})
            if s.path=="/upload":
                ROOT.mkdir(exist_ok=True); p = ROOT/f"upload_{int(time.time()*1000)}.zip"; p.write_bytes(body)
                return s.send({"path":str(p)})
            kind = s.path[1:]
            if kind not in ("import","train","synth"): raise ValueError("不明な操作")
            with LOCK:
                if STATE["busy"]: raise ValueError("別の処理が実行中です")
                STATE["busy"] = True
            threading.Thread(target=job,args=(kind,json.loads(body)),daemon=True).start()
            s.send({"ok":True})
        except Exception as e: s.send({"error":str(e)})

def main():
    ROOT.mkdir(exist_ok=True)
    port = int(sys.argv[1]) if len(sys.argv)>1 else 8765
    server = ThreadingHTTPServer(("127.0.0.1",port),Handler)
    url = f"http://127.0.0.1:{port}"; print("KAshow:",url)
    threading.Timer(1,lambda: webbrowser.open(url)).start()
    server.serve_forever()
