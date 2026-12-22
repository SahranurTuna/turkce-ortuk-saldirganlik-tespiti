"""Tek bir yorum için LIME açıklaması: hangi kelimeler 'Örtük' sınıfına iter / uzaklaştırır.
Örnek: python src/lime_acikla.py --model modeller/nihai_s42 --metin "Ne kadar da zekisin, bu işi üç günde bitirmen büyük başarı."
"""
import argparse, sys, os
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onisleme import temizle, ETIKETLER
from ortak import VeriHatasi, bilgi_oku, model_kontrol

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--metin", required=True)
ap.add_argument("--sinif", type=int, default=2); ap.add_argument("--ornek", type=int, default=500); A = ap.parse_args()
try:
    model_kontrol(A.model); B = bilgi_oku(A.model)
    x = temizle(A.metin, B["harf_tekrari"])
    if not x:
        raise VeriHatasi("Ön işlemeden sonra analiz edilecek metin kalmadı.")
except VeriHatasi as h:
    sys.exit(f"HATA: {h}")
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(A.model); m = AutoModelForSequenceClassification.from_pretrained(A.model).to(dev).eval()


@torch.no_grad()
def olas(L):
    out = []
    for i in range(0, len(L), 32):
        e = tok(list(L[i:i + 32]), truncation=True, max_length=B["max_len"], padding=True, return_tensors="pt").to(dev)
        out.append(torch.softmax(m(**e).logits.float(), -1).cpu().numpy())
    return np.vstack(out)


p = olas([x])[0]
print("Tahmin:", ETIKETLER[int(p.argmax())], {ETIKETLER[i]: round(float(p[i]), 3) for i in range(3)})
e = LimeTextExplainer(class_names=list(ETIKETLER.values()), split_expression=r"\s+", bow=False, random_state=0)
for w, v in e.explain_instance(x, olas, labels=(A.sinif,), num_features=10, num_samples=A.ornek).as_list(label=A.sinif):
    print(f"{v:+.3f}  {w}")
