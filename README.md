# KAshow (研究プロトタイプ)
## 導入
    pip install -r requirements.txt
    python get_vocoder.py
    python run.py
## 確認
    python -m unittest discover -s tests -t .
    python check_timing.py プロジェクト名 曲.ust
## ライセンス
- ボコーダー PC-NSF-HiFiGAN (OpenVPI): CC BY-NC-SA 4.0。非営利に限る。kashow_data/vocoder/NOTICE.txt を参照。
- UTAU音源: 各音源の利用規約に従う。学習モデルと生成物の配布可否も規約で確認する。
