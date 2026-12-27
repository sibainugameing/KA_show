"""UTAUのタイミング規則と、フレーズ全体で1本のピッチ曲線"""
import numpy as np

def arrange(db, notes, search, phon):
    units, t, prev, warnings = [], 0., "-", []
    for n in notes:
        lyric, num, dur = n["lyric"], n["num"], n["dur"]
        if num is None or lyric == "っ": prev = "-"; t += dur; continue   # 休符・促音は無音
        if lyric in ("+","ー","-") and units and abs(units[-1]["off"]-t) < 1e-6:
            u = units[-1]; u["pitches"].append((t,num)); u["off"] = t+dur; t += dur; continue
        if lyric in ("+","ー","-"): lyric = "あ"
        i, conf = search(db, lyric, "n" if prev=="N" else prev, num)
        e = db["entries"][i]; c, v = phon(lyric)
        if conf < .9: warnings.append(f"{lyric} → {e['alias']}（代用。信頼度 {conf}）")
        units.append(dict(i=i, e=e, c=c, v=v, vol=n["vol"], on=t, off=t+dur, pitches=[(t,num)], note=n))
        prev = v; t += dur
    for k,u in enumerate(units):
        e, n = u["e"], u["note"]; speed = 2**(n.get("vel",100)/100-1)
        # 子音速度は先行発声・オーバーラップの指定値にも掛かる
        pre = max(n.get("pre", e["pre"]/1000)/speed, 0); ovl = n.get("ovl", e["overlap"]/1000)/speed
        stp = n.get("stp", 0.); p = units[k-1] if k else None
        if p:   # UTAUの自動調整: 前が音符なら長さの半分、休符なら休符の長さまで
            gap = u["on"]-p["off"]; room = gap if gap > 1e-6 else (p["off"]-p["pitches"][-1][0])/2
            if pre-ovl > room > 0:
                r = room/(pre-ovl); stp += pre*(1-r)*speed; pre *= r; ovl *= r
        u.update(pre=pre, ovl=min(max(ovl,0),pre+u["off"]-u["on"]), stp=stp, speed=speed, start=u["on"]-pre)
    for k,u in enumerate(units):
        nx = units[k+1] if k+1 < len(units) else None
        if nx and (nx["start"]+nx["ovl"] < u["off"] or abs(nx["on"]-u["off"]) < 1e-6):
            u["end"], u["fade_out"] = nx["start"]+nx["ovl"], max(nx["ovl"],.005)
        else: u["end"], u["fade_out"] = u["off"], .035
        u["end"] = max(u["end"], u["start"]+.03)
    return units, t, warnings

def pitch_curve(u, times, vibrato):
    """WORLD/AVT用の簡易ピッチ"""
    m = np.full(len(times), float(u["pitches"][0][1]))
    for (_,a),(t,b) in zip(u["pitches"], u["pitches"][1:]):
        m += (b-a)*(.5-.5*np.cos(np.pi*np.clip((times-t+.03)/.06,0,1)))
    m += vibrato/100*np.sin(2*np.pi*5.5*(times-u["on"]))*np.clip((times-u["on"]-.35)/.25,0,1)
    return 440*2**((m-69)/12)

def phrase_f0(notes, times, vibrato):
    """全音符から連続したF0を作る。USTのピッチベンドとビブラートがあれば優先"""
    seq, t = [], 0.
    for n in notes:
        if n["num"] is not None: seq.append((t, n))
        t += n["dur"]
    m = np.full(len(times), float(seq[0][1]["num"])); prev = None
    for on, n in seq:
        num = n["num"]; joined = prev is not None and abs(prev[0]+prev[1]["dur"]-on) < 1e-6
        before = prev[1]["num"] if joined else num
        if not joined: m[times >= on-.15] = num
        else: m[times >= on] = num
        bend = n.get("bend")
        if bend:
            xs, ys, shapes = [on+bend["x"]], [before-num if joined else bend["y"]], []
            for k,w in enumerate(bend["w"]):
                xs.append(xs[-1]+max(w,0))
                ys.append(bend["h"][k] if k < len(bend["h"]) and k < len(bend["w"])-1 else 0.)
                shapes.append(bend["m"][k] if k < len(bend["m"]) else "")
            for k,shape in enumerate(shapes):
                sel = (times >= xs[k]) & (times < xs[k+1])
                r = (times[sel]-xs[k])/max(xs[k+1]-xs[k],1e-6)
                r = r if shape=="s" else np.sin(r*np.pi/2) if shape=="r" else 1-np.cos(r*np.pi/2) if shape=="j" else .5-.5*np.cos(r*np.pi)
                m[sel] = num+ys[k]+(ys[k+1]-ys[k])*r
            m[(times >= xs[-1]) & (times < on+n["dur"])] = num
        elif joined and before != num:
            sel = (times >= on-.04) & (times < on+.04)
            m[sel] = before+(num-before)*(.5-.5*np.cos(np.pi*(times[sel]-on+.04)/.08))
        end = on+n["dur"]
        if "vbr" in n:
            length, period, depth, fin, fout, phase, height, _ = n["vbr"]
            span = n["dur"]*length/100; start = end-span
            sel = (times >= start) & (times < end)
            if span > 0 and period > 0:
                x = times[sel]-start
                env = np.minimum(np.clip(x/max(span*fin/100,1e-3),0,1), np.clip((span-x)/max(span*fout/100,1e-3),0,1))
                m[sel] += depth/100*(env*np.sin(2*np.pi*(x/(period/1000)+phase/100))+height/100)
        else:
            sel = (times >= on) & (times < end); x = times[sel]-on
            m[sel] += vibrato/100*np.sin(2*np.pi*5.5*x)*np.clip((x-.35)/.25,0,1)
        prev = (on, n)
    return 440*2**((m-69)/12)
