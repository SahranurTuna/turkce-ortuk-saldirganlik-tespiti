# Klasik temel modeller: TF-IDF (kelime 1-2 + karakter 2-5) + Logistic Regression / Linear SVM.
# Egitim verisi: secilen BERTurk ile ayni (A1 train + ayrisan ortuk adaylari 0.5 agirlik). C yalniz dogrulama ile secilir.
# Ayrica asiri harf tekrari normallestirmesi (3+ ayni harf -> 2) ile/siz karsilastirilir. Hicbir mevcut dosyanin uzerine yazmaz.
import sys, re, json, os
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; D = V + r"\veri\asama1"; O = V + r"\sonuclar\klasik"; os.makedirs(O, exist_ok=True)
oku = lambda a: pd.read_csv(D + rf"\{a}.csv", dtype=str, keep_default_na=False)
tr, va, te = oku("train"), oku("validation"), oku("test")
a = pd.read_csv(V + r"\toplu\islenmis\asama1_ayrisan.csv", dtype=str, keep_default_na=False)
a = a[(a.claude == "2") | (a.ikinci == "2")]
nrm = lambda s: re.sub(r"\s+", " ", str(s).lower()).strip()
vv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([a.metin, va.metin, te.metin, tr.metin]).map(nrm))
A = vv.transform(a.metin.map(nrm))
yak = np.maximum(cosine_similarity(A, vv.transform(va.metin.map(nrm))).max(1), cosine_similarity(A, vv.transform(te.metin.map(nrm))).max(1))
a = a[(yak < 0.80) & ~a.metin.isin(tr.metin)]
a[["id", "metin"]].to_csv(O + r"\egitim_ayrisan_listesi.csv", index=False, encoding="utf-8-sig")
X = pd.concat([tr.metin, a.metin]).tolist(); y = np.r_[tr.label.astype(int), np.full(len(a), 2)]; w = np.r_[np.ones(len(tr)), np.full(len(a), 0.5)]
yv = va.label.astype(int).values; yt = te.label.astype(int).values
k = pd.read_csv(V + r"\test_v22\test_v22_etiketler.csv", dtype=str).set_index("id"); k = k[k.kabul == "True"]; yk = k.C.astype(int).values
TEKRAR = re.compile(r"([^\W\d_])\1{2,}")
def on(s, harf): return TEKRAR.sub(r"\1\1", s) if harf else s
def ozellik(harf):
    f = lambda L: [on(s, harf).lower() for s in L]
    wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    Xt = hstack([wv.fit_transform(f(X)), cv.fit_transform(f(X))]).tocsr()
    T = lambda L: hstack([wv.transform(f(L)), cv.transform(f(L))]).tocsr()
    return Xt, T(va.metin), T(te.metin)
def m(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"macro_f1": round(f1_score(y, p, average="macro"), 3), **{f"{n}_{q}": round(float(v[i]), 3) for i, n in enumerate(["normal", "acik", "ortuk"]) for q, v in (("p", pr), ("r", rc), ("f1", f1))}}
sonuc = {}
for harf in (False, True):
    Xt, Xv, Xs = ozellik(harf)
    for ad, mk in (("LR", lambda c: LogisticRegression(C=c, max_iter=3000, class_weight="balanced")), ("SVM", lambda c: LinearSVC(C=c, class_weight="balanced"))):
        en = max(((c, f1_score(yv, mk(c).fit(Xt, y, sample_weight=w).predict(Xv), average="macro")) for c in (0.1, 0.3, 1, 3, 10)), key=lambda x: x[1])
        cl = mk(en[0]).fit(Xt, y, sample_weight=w); pv, pt = cl.predict(Xv), cl.predict(Xs)
        ps = pd.Series(pt, index=te.id).loc[k.index].values
        anah = f"{ad}_{'harf_norm' if harf else 'ham'}"
        sonuc[anah] = {"C": en[0], "dogrulama": m(yv, pv), "test421": m(yt, pt), "test_v22": m(yk, ps), "test421_karisiklik": confusion_matrix(yt, pt, labels=[0, 1, 2]).tolist()}
        pd.DataFrame({"id": te.id, "gercek": yt, "tahmin": pt}).to_csv(O + rf"\{anah}_test_tahmin.csv", index=False)
        print(anah, "C", en[0], "dogr", sonuc[anah]["dogrulama"]["macro_f1"], sonuc[anah]["dogrulama"]["ortuk_f1"], "test421", sonuc[anah]["test421"]["macro_f1"], sonuc[anah]["test421"]["ortuk_f1"], "v22", sonuc[anah]["test_v22"]["macro_f1"], sonuc[anah]["test_v22"]["ortuk_f1"], flush=True)
json.dump(sonuc, open(O + r"\klasik_sonuclar.json", "w", encoding="utf-8"), indent=1)

