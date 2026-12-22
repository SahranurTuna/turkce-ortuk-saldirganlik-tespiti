"""Kayıtlı bir modeli etiketli bir CSV üzerinde değerlendirir (ör. YouTube dış test kümesi).
CSV: metin, etiket (0 Normal, 1 Açık, 2 Örtük, -1 belirsiz -> değerlendirme dışı).
Örnek: python src/degerlendir.py --model modeller/nihai_s42 --csv youtube_test.csv
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onisleme import temizle
from ortak import VeriHatasi, bilgi_oku, model_kontrol, oku_degerlendirme, olc

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--csv", required=True); ap.add_argument("--cikti")
A = ap.parse_args()
try:
    d, belirsiz = oku_degerlendirme(A.csv)
    model_kontrol(A.model); B = bilgi_oku(A.model)
    L = d.metin.map(lambda s: temizle(s, B["harf_tekrari"])).tolist()
    if not all(L):
        raise VeriHatasi(f"{A.csv}: ön işlemeden sonra boş kalan {sum(not s for s in L)} metin var.")
except VeriHatasi as h:
    sys.exit(f"HATA: {h}")

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(A.model); m = AutoModelForSequenceClassification.from_pretrained(A.model).to(dev).eval()
P = []
with torch.no_grad():
    for i in range(0, len(L), 64):
        e = tok(L[i:i + 64], truncation=True, max_length=B["max_len"], padding=True, return_tensors="pt").to(dev)
        P.append(m(**e).logits.float().argmax(-1).cpu().numpy())
p = np.concatenate(P)
s = {**olc(d.etiket.astype(int), p), "belirsiz_cikarilan": belirsiz}
print(json.dumps(s, ensure_ascii=False, indent=1))
if A.cikti: d.assign(tahmin=p).to_csv(A.cikti, index=False, encoding="utf-8-sig")
