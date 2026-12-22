# YouTube dis test kumesi degerlendirmesi. Yalniz test icindir: egitimde ve model seciminde kullanilmaz.
# Girdi: UTF-8 CSV, sutunlar id, metin, etiket (0 Normal, 1 Acik, 2 Ortuk, -1 belirsiz; -1 degerlendirme disi).
# Kullanim: egitim_env\Scripts\python -I kod\33_youtube_degerlendir.py "C:\...\youtube_etiketli.csv"
import sys, json, re, unicodedata, os, hashlib
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; O = V + r"\sonuclar\youtube"; os.makedirs(O, exist_ok=True)
S = json.load(open(V + r"\sonuclar\nihai\secim.json", encoding="utf-8"))
yol = sys.argv[1]
d = pd.read_csv(yol, dtype=str, keep_default_na=False, encoding="utf-8-sig"); d.columns = [c.strip().lower() for c in d.columns]
eksik = {"id", "metin", "etiket"} - set(d.columns)
if eksik: sys.exit(f"eksik sutun: {eksik}")
d["etiket"] = d.etiket.str.strip()
gec = ~d.etiket.isin(["0", "1", "2", "-1"])
if gec.any(): sys.exit(f"gecersiz etiket satirlari: {d[gec].id.tolist()[:10]}")
n0 = len(d); d = d[d.etiket != "-1"].copy()
# Egitim verisiyle ayni on isleme: e-posta/URL/kullanici adi maskeleme, ironi hashtag'i silme, (secime gore) harf tekrari
IRONI = re.compile(r"#\w*(ironi|irony|sarcas|sarkaz|ironik)\w*", re.I); TEKRAR = re.compile(r"([^\W\d_])\1{2,}")
def temizle(s):
    s = unicodedata.normalize("NFC", str(s))
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<EPOSTA>", s); s = re.sub(r"https?://\S+|www\.\S+", "<URL>", s)
    s = re.sub(r"(?<!\w)@\w+", "@USER", s)
    s = re.sub(r"(?<!\d)(\+?90[\s-]?)?0?\(?[2-5]\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)", "<TELEFON>", s)
    s = re.sub(r"[ \t]+", " ", IRONI.sub(" ", s)).strip()
    return TEKRAR.sub(r"\1\1", s) if S["norm"] else s
d["m"] = d.metin.map(temizle); y = d.etiket.astype(int).values
# Egitim/test ile birebir cakisma kontrolu (bilgi)
nrm = lambda s: re.sub(r"\W+", "", str(s).lower())
eg = set(pd.read_csv(V + r"\veri\asama1\train.csv", dtype=str, keep_default_na=False).metin.map(nrm))
cak = int(d.m.map(nrm).isin(eg).sum())
def m(y, p):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"macro_f1": round(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0), 3),
            **{f"{n}_{q}": round(float(v[i]), 3) for i, n in enumerate(["normal", "acik", "ortuk"]) for q, v in (("p", pr), ("r", rc), ("f1", f1))},
            "karisiklik": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}
dev = "cuda" if torch.cuda.is_available() else "cpu"
sonuc = {"dosya": yol, "sha256": hashlib.sha256(open(yol, "rb").read()).hexdigest(), "satir": n0, "degerlendirilen": len(d),
         "belirsiz_cikarilan": n0 - len(d), "dagilim": d.etiket.value_counts().to_dict(), "egitimle_birebir_cakisma": cak, "berturk": {}}
P = []
for s in S["seeds"]:
    p = V + rf"\modeller\nihai_{S['mod']}_norm{int(S['norm'])}_s{s}"
    tok = AutoTokenizer.from_pretrained(p); mod = AutoModelForSequenceClassification.from_pretrained(p).to(dev).eval(); pr = []
    with torch.no_grad():
        for i in range(0, len(d), 64):
            e = tok(d.m.iloc[i:i + 64].tolist(), truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            pr.append(mod(**e).logits.float().argmax(-1).cpu().numpy())
    pr = np.concatenate(pr); P.append(pr); sonuc["berturk"][s] = m(y, pr)
    del mod; torch.cuda.empty_cache()
ort = {k: f"{np.mean([sonuc['berturk'][s][k] for s in S['seeds']]):.3f} ± {np.std([sonuc['berturk'][s][k] for s in S['seeds']]):.3f}" for k in ("macro_f1", "normal_f1", "acik_f1", "ortuk_f1", "ortuk_p", "ortuk_r")}
sonuc["berturk_ortalama"] = ort
# Klasik temel model (TF-IDF + LR), ayni egitim verisi ve dogrulamada secilmis C ile yeniden kurulur
sys.argv = [sys.argv[0]]
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
kl = json.load(open(V + r"\sonuclar\klasik\klasik_sonuclar.json"))
tr = pd.read_csv(V + r"\veri\asama1\train.csv", dtype=str, keep_default_na=False)
a = pd.read_csv(V + r"\sonuclar\klasik\egitim_ayrisan_listesi.csv", dtype=str, keep_default_na=False)
X = pd.concat([tr.metin, a.metin]).tolist(); yy = np.r_[tr.label.astype(int), np.full(len(a), 2)]; w = np.r_[np.ones(len(tr)), np.full(len(a), 0.5)]
f = lambda L: [s.lower() for s in L]
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
Xt = hstack([wv.fit_transform(f(X)), cv.fit_transform(f(X))]).tocsr()
lr = LogisticRegression(C=kl["LR_ham"]["C"], max_iter=3000, class_weight="balanced").fit(Xt, yy, sample_weight=w)
pl = lr.predict(hstack([wv.transform(f(d.m)), cv.transform(f(d.m))]).tocsr()); sonuc["tfidf_lr"] = m(y, pl)
d["berturk_tahmin"] = P[S["seeds"].index(S["dagitim_seed"])]; d["lr_tahmin"] = pl
d[["id", "metin", "etiket", "berturk_tahmin", "lr_tahmin"]].to_csv(O + r"\youtube_tahminler.csv", index=False, encoding="utf-8-sig")
json.dump(sonuc, open(O + r"\youtube_sonuc.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: sonuc[k] for k in ("degerlendirilen", "belirsiz_cikarilan", "dagilim", "egitimle_birebir_cakisma", "berturk_ortalama")}, ensure_ascii=False, indent=1))
print("TF-IDF+LR:", {k: sonuc["tfidf_lr"][k] for k in ("macro_f1", "ortuk_f1")}, "karisiklik BERTurk:", sonuc["berturk"][S["dagitim_seed"]]["karisiklik"])

