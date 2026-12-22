"""Başlangıç (baseline) modelleri: TF-IDF (kelime 1-2 + karakter 2-5 gram) + Logistic Regression / Linear SVM.
C değeri yalnız doğrulama kümesiyle seçilir. Girdi klasörü bert_egit.py ile aynıdır.
Örnek: python src/klasik.py --veri veri
"""
import argparse, json, os, sys
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import VeriHatasi, cakisma_kontrol, macro_f1, oku_egitim, olc

ap = argparse.ArgumentParser(); ap.add_argument("--veri", required=True); A = ap.parse_args()
try:
    tr, va, te = (oku_egitim(A.veri, ad) for ad in ("train", "validation", "test"))
    cakisma_kontrol({"train": tr, "validation": va, "test": te})
except VeriHatasi as h:
    sys.exit(f"HATA: {h}")
w = tr["w"].values
f = lambda L: [s.lower() for s in L]
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
Xt = hstack([wv.fit_transform(f(tr.metin)), cv.fit_transform(f(tr.metin))]).tocsr()
T = lambda d: hstack([wv.transform(f(d.metin)), cv.transform(f(d.metin))]).tocsr()
y, yv, yt = tr.label.astype(int), va.label.astype(int), te.label.astype(int)
sonuc = {}
for ad, mk in (("LR", lambda c: LogisticRegression(C=c, max_iter=3000, class_weight="balanced")), ("SVM", lambda c: LinearSVC(C=c, class_weight="balanced"))):
    c = max((0.1, 0.3, 1, 3, 10), key=lambda c: macro_f1(yv, mk(c).fit(Xt, y, sample_weight=w).predict(T(va))))
    m = mk(c).fit(Xt, y, sample_weight=w); ov, ot = olc(yv, m.predict(T(va))), olc(yt, m.predict(T(te)))
    sonuc[ad] = {"C": c, "dogrulama_macro": ov["macro_f1"], "dogrulama_ortuk": ov["sinif"]["Ortuk"]["F1"],
                 "test_macro": ot["macro_f1"], "test_ortuk": ot["sinif"]["Ortuk"]["F1"]}
print(json.dumps(sonuc, indent=1))
