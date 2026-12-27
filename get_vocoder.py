"""OpenVPI の PC-NSF-HiFiGAN を取得する。ライセンス: CC BY-NC-SA 4.0 (非営利)"""
import io, urllib.request, zipfile
from pathlib import Path

NAME = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"
URL = f"https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/{NAME}.oudep"

if __name__ == "__main__":
    out = Path("kashow_data/vocoder"); out.mkdir(parents=True, exist_ok=True)
    print("ダウンロード中(約50MB)...")
    data = urllib.request.urlopen(URL, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in (NAME+".onnx", "NOTICE.txt"): (out/n).write_bytes(z.read(n))
    print("完了:", out/(NAME+".onnx"))
