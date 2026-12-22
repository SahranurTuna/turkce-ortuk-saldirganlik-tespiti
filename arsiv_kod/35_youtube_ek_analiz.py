# YouTube dis testi ek analiz: TF-IDF+SVM, bootstrap guven araliklari, konu bazinda sonuc, hata ornekleri. Salt okunur girdiler.
import sys, json, numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, confusion_matrix, precision_recall_fscore_support
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; O = V + r"\sonuclar\youtube"
p = pd.read_csv(O + r"\youtube_tahminler.csv", dtype=str, keep_default_na=False)
orj = pd.read_csv(V + r"\veri\youtube\youtube_insan_etiketleri_seed42_orijinal.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("id")
p["konu"] = orj.loc[p.id, "topic"].values
y = p.etiket.astype(int).values; pb = p.berturk_tahmin.astype(int).values; pl = p.lr_tahmin.astype(int).values
kl = json.load(open(V + r"\sonuclar\klasik\klasik_sonuclar.json"))
tr = pd.read_csv(V + r"\veri\asama1\train.csv", dtype=str, keep_default_na=False)
a = pd.read_csv(V + r"\sonuclar\klasik\egitim_ayrisan_listesi.csv", dtype=str, keep_default_na=False)
X = pd.concat([tr.metin, a.metin]).tolist(); yy = np.r_[tr.label.astype(int), np.full(len(a), 2)]; w = np.r_[np.ones(len(tr)), np.full(len(a), 0.5)]
f = lambda L: [s.lower() for s in L]
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
Xt = hstack([wv.fit_transform(f(X)), cv.fit_transform(f(X))]).tocsr()
ys = json.load(open(O + r"\youtube_sonuc.json", encoding="utf-8"))
import re, unicodedata
svm = LinearSVC(C=kl["SVM_ham"]["C"], class_weight="balanced").fit(Xt, yy, sample_weight=w)
# 33 ile ayni on isleme: metin sutunu 33'te temizlenmisti; burada ayni temizlik
IRONI = re.compile(r"#\w*(ironi|irony|sarcas|sarkaz|ironik)\w*", re.I)
def temizle(s):
    s = unicodedata.normalize("NFC", str(s)); s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<EPOSTA>", s); s = re.sub(r"https?://\S+|www\.\S+", "<URL>", s)
    s = re.sub(r"(?<!\w)@\w+", "@USER", s); s = re.sub(r"(?<!\d)(\+?90[\s-]?)?0?\(?[2-5]\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)", "<TELEFON>", s)
    return re.sub(r"[ \t]+", " ", IRONI.sub(" ", s)).strip()
m_ = p.metin.map(temizle)
ps = svm.predict(hstack([wv.transform(f(m_)), cv.transform(f(m_))]).tocsr())
AD = ["Normal", "Açık", "Örtük"]
def ozet(ad, pr):
    P, R, F, S = precision_recall_fscore_support(y, pr, labels=[0, 1, 2], zero_division=0)
    return f"| {ad} | {f1_score(y, pr, average='macro'):.3f} | " + " | ".join(f"{F[i]:.3f}" for i in range(3)) + f" | {P[2]:.3f} / {R[2]:.3f} |"
rng = np.random.default_rng(0); B = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
ci = lambda pr, fn: np.percentile([fn(y[b], pr[b]) for b in B], [2.5, 97.5])
mac = lambda a, b: f1_score(a, b, labels=[0, 1, 2], average="macro", zero_division=0); ort = lambda a, b: f1_score(a, b, labels=[2], average="macro", zero_division=0)
L = ["| Model | Macro F1 | Normal F1 | Açık F1 | Örtük F1 | Örtük P / R |", "|---|---|---|---|---|---|"]
L += [f"| BERTurk nihai (3 seed ort.) | {ys['berturk_ortalama']['macro_f1']} | {ys['berturk_ortalama']['normal_f1']} | {ys['berturk_ortalama']['acik_f1']} | {ys['berturk_ortalama']['ortuk_f1']} | {ys['berturk_ortalama']['ortuk_p']} / {ys['berturk_ortalama']['ortuk_r']} |",
      ozet("BERTurk nihai, seed 42", pb), ozet("TF-IDF + Logistic Regression", pl), ozet("TF-IDF + Linear SVM", ps)]
c1, c2 = ci(pb, mac), ci(pb, ort)
L += ["", f"Bootstrap %95 aralık (BERTurk seed 42, 2.000 yeniden örnekleme): macro F1 {c1[0]:.2f}–{c1[1]:.2f}, örtük F1 {c2[0]:.2f}–{c2[1]:.2f}. Açık sınıfında yalnız 18 örnek var; açık F1 çok oynak."]
cm = confusion_matrix(y, pb, labels=[0, 1, 2])
L += ["", "Karışıklık (BERTurk seed 42; satır gerçek):", "", "| gerçek \\ tahmin | Normal | Açık | Örtük |", "|---|---|---|---|"] + [f"| {AD[i]} | " + " | ".join(map(str, cm[i])) + " |" for i in range(3)]
L += ["", "Konu bazında (BERTurk seed 42):", "", "| Konu | n | doğruluk | örtük (gerçek) | örtük yakalanan |", "|---|---|---|---|---|"]
for k, g in p.assign(y=y, pb=pb).groupby("konu"):
    L.append(f"| {k} | {len(g)} | {(g.y == g.pb).mean():.2f} | {(g.y == 2).sum()} | {((g.y == 2) & (g.pb == 2)).sum()} |")
L += ["", "Kaçırılan örtük örneklerden 8'i (gerçek Örtük → tahmin):", ""]
L += [f"- {AD[r.pb]}: {r.metin[:160]}" for r in p.assign(y=y, pb=pb)[lambda x: (x.y == 2) & (x.pb != 2)].head(8).itertuples()]
L += ["", "Yanlışlıkla Örtük denenler:", ""] + [f"- gerçek {AD[r.y]}: {r.metin[:160]}" for r in p.assign(y=y, pb=pb)[lambda x: (x.y != 2) & (x.pb == 2)].itertuples()]
open(O + r"\youtube_rapor.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
