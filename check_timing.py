"""ボコーダーもAIも使わず、原音をタイミング計算の位置にそのまま置く。
使い方: python check_timing.py プロジェクト名 曲.ust  → timing.wav と timing.csv
音程は原音のまま。拍・子音の位置・エイリアス選択だけを確認する。"""
import csv, sys, wave
from pathlib import Path
import numpy as np
from kashow.config import SR
from kashow.utau.voicebank import load_bank, search
from kashow.utau.phoneme import phon
from kashow.utau.timing import arrange
from kashow.utau.ust import parse_ust

def place(units, total, seg):
    lead = max([0.]+[-u["start"] for u in units])
    out = np.zeros(int((total+lead+.1)*SR)+1)
    for u in units:
        x = seg[f"x{u['i']}"][int(u["stp"]*SR):]
        size = int((u["end"]-u["start"])*SR); y = np.zeros(size); y[:min(size,len(x))] = x[:size]
        t = np.arange(size)/SR
        y *= np.minimum(np.clip(t/max(u["ovl"],.005),0,1), np.clip((size/SR-t)/u["fade_out"],0,1))
        a = int(round((u["start"]+lead)*SR)); y = y[:len(out)-a]; out[a:a+len(y)] += y
    return out, lead

def main():
    name, ust = sys.argv[1], Path(sys.argv[2])
    db, seg = load_bank(name)
    units, total, warnings = arrange(db, parse_ust(ust.read_bytes())["notes"], search, phon)
    y, lead = place(units, total, seg)
    with wave.open("timing.wav","wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(y,-1,1)*32767).astype("<i2").tobytes())
    with open("timing.csv","w",newline="",encoding="utf-8-sig") as f:
        c = csv.writer(f); c.writerow(["alias","拍の位置(s)","開始(s)","終了(s)","先行発声(ms)","オーバーラップ(ms)"])
        for u in units:
            c.writerow([u["e"]["alias"]]+[round(u[k]+lead,3) for k in ("on","start","end")]+[round(u["pre"]*1000,1),round(u["ovl"]*1000,1)])
    print("\n".join(warnings)); print(f"timing.wav / timing.csv を出力しました（冒頭 {lead*1000:.0f}ms は先行発声）")

if __name__ == "__main__": main()
