"""Başlangıç (baseline) modelleri: TF-IDF (kelime 1-2 + karakter 2-5 gram) + Logistic Regression / Linear SVM.
C değeri yalnız doğrulama kümesiyle seçilir. Girdi klasörü bert_egit.py ile aynıdır.
Örnek: python src/klasik.py --veri veri
"""
import argparse, os, json
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser(); ap.add_argument("--veri", required=True); A = ap.parse_args()
oku = lambda a: pd.read_csv(os.path.join(A.veri, f"{a}.csv"), dtype=str, keep_default_na=False)
tr, va, te = oku("train"), oku("validation"), oku("test")
w = tr["w"].astype(float).values if "w" in tr else np.ones(len(tr))
f = lambda L: [s.lower() for s in L]
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
Xt = hstack([wv.fit_transform(f(tr.metin)), cv.fit_transform(f(tr.metin))]).tocsr()
T = lambda d: hstack([wv.transform(f(d.metin)), cv.transform(f(d.metin))]).tocsr()
y, yv, yt = tr.label.astype(int), va.label.astype(int), te.label.astype(int)
sonuc = {}
for ad, mk in (("LR", lambda c: LogisticRegression(C=c, max_iter=3000, class_weight="balanced")), ("SVM", lambda c: LinearSVC(C=c, class_weight="balanced"))):
    c = max((0.1, 0.3, 1, 3, 10), key=lambda c: f1_score(yv, mk(c).fit(Xt, y, sample_weight=w).predict(T(va)), average="macro"))
    m = mk(c).fit(Xt, y, sample_weight=w); pv, pt = m.predict(T(va)), m.predict(T(te))
    sonuc[ad] = {"C": c, "dogrulama_macro": f1_score(yv, pv, average="macro"), "dogrulama_ortuk": f1_score(yv, pv, labels=[2], average="macro"),
                 "test_macro": f1_score(yt, pt, average="macro"), "test_ortuk": f1_score(yt, pt, labels=[2], average="macro")}
print(json.dumps(sonuc, indent=1))
