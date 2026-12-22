"""Kayıtlı bir modeli etiketli bir CSV üzerinde değerlendirir (ör. YouTube dış test kümesi).
CSV: id, metin, etiket (0 Normal, 1 Açık, 2 Örtük, -1 belirsiz -> değerlendirme dışı).
Örnek: python src/degerlendir.py --model modeller/nihai_s42 --csv youtube_test.csv
"""
import argparse, json, sys, os
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
sys.path.insert(0, os.path.dirname(__file__)); from onisleme import temizle

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--csv", required=True); ap.add_argument("--cikti")
A = ap.parse_args()
d = pd.read_csv(A.csv, dtype=str, keep_default_na=False, encoding="utf-8-sig"); d.columns = [c.strip().lower() for c in d.columns]
d = d.rename(columns={"text": "metin", "label": "etiket"}); d = d[d.etiket.str.strip() != "-1"].copy()
y = d.etiket.astype(int).values
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(A.model); m = AutoModelForSequenceClassification.from_pretrained(A.model).to(dev).eval()
L = d.metin.map(temizle).tolist(); P = []
with torch.no_grad():
    for i in range(0, len(L), 64):
        e = tok(L[i:i + 64], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
        P.append(m(**e).logits.float().argmax(-1).cpu().numpy())
p = np.concatenate(P)
pr, rc, f, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
s = {"n": int(len(y)), "macro_f1": f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0),
     "sinif": {n: {"P": float(pr[i]), "R": float(rc[i]), "F1": float(f[i]), "destek": int(sup[i])} for i, n in enumerate(["Normal", "Acik", "Ortuk"])},
     "karisiklik": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}
print(json.dumps(s, ensure_ascii=False, indent=1))
if A.cikti: d.assign(tahmin=p).to_csv(A.cikti, index=False, encoding="utf-8-sig")
