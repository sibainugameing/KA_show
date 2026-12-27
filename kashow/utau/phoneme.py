import re

KANA = {"":"あいうえお","k":"かきくけこ","s":"さしすせそ","t":"たちつてと","n":"なにぬねの","h":"はひふへほ",
        "m":"まみむめも","r":"らりるれろ","g":"がぎぐげご","z":"ざじずぜぞ","d":"だぢづでど","b":"ばびぶべぼ","p":"ぱぴぷぺぽ"}
TABLE = {ch:(c,v) for c,row in KANA.items() for ch,v in zip(row,"aiueo")}
TABLE.update({"や":("y","a"),"ゆ":("y","u"),"よ":("y","o"),"わ":("w","a"),"を":("","o"),"ん":("","N"),"ゔ":("v","u")})
SMALL = dict(zip("ぁぃぅぇぉゃゅょ","aiueoauo"))
CONS = ["","k","s","t","n","h","m","r","g","z","d","b","p","y","w","v","sh","ch","j","ts","f"]
CONS += [c+"y" for c in CONS[1:13]]
VOWS = ["-","a","i","u","e","o","N"]

TABLE.update({"し":("sh","i"),"ち":("ch","i"),"つ":("ts","u"),"じ":("j","i"),"ぢ":("j","i"),"ふ":("f","u"),"づ":("z","u")})

def phon(alias):
    """エイリアス/歌詞 → (子音, 母音)。VCV・CVVC・ローマ字に対応"""
    last = (alias.strip().split() or [""])[-1]
    kana = "".join(chr(ord(c)-96) if "ァ"<=c<="ヴ" else c for c in last)
    m = re.search(r"([ぁ-ゔ])([ぁぃぅぇぉゃゅょ]?)", kana)
    if m and m[1] in TABLE:
        c, v = TABLE[m[1]]
        if m[2]:
            v = SMALL[m[2]]
            if m[2] in "ゃゅょ" and c+"y" in CONS: c += "y"
        return c, v
    m = re.match(r"(sh|ch|ts|[kstnhmrgzdbpjfvyw]y?)?([aiueo])?", last.lower())
    c, v = m[1] or "", m[2] or ("N" if last.lower() in ("n","nn") else "-")
    if last.lower() in ("n","nn"): c = ""
    return (c if c in CONS else ""), v

