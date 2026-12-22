# Pilot setini hazirlar: 400 ornek, yalniz egitim+dogrulama verisinden, test haric.
# Orijinal dosyalara yazmaz. Ciktilar: v2/pilot/
import sys, re, json, hashlib, unicodedata
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.stdout.reconfigure(encoding="utf-8")
B = r"C:\Users\ASUS\Desktop\NLP_Denetim"
CK = B + r"\girdi\teknik_paket\ml_checkpoint"
V = B + r"\girdi\veri_paketi\veri"
OUT = B + r"\v2\pilot"
SEED = 20261218
rng = np.random.default_rng(SEED)

tr = pd.read_csv(CK + r"\train.csv"); va = pd.read_csv(CK + r"\validation.csv"); te = pd.read_csv(CK + r"\test.csv")
tr["split_v1"] = "train"; va["split_v1"] = "validation"
tv = pd.concat([tr, va], ignore_index=True)
lf = pd.read_csv(V + r"\labeling_final_3000.csv")[["id", "original_label"]]
tv = tv.merge(lf, on="id", how="left")

# Kullanicinin daha once gordugu 100 ornek pilot disinda tutulur (hafiza etkisi)
seen = set()
for fn in ["human_validation_final_100.csv", "human_validation_seed42.csv", "human_ai_comparison_100.csv"]:
    try:
        d = pd.read_csv(V + "\\" + fn)
        if "id" in d.columns: seen |= set(d["id"])
    except Exception as e:
        print("okunamadi", fn, e)
print("insanin onceden gordugu id:", len(seen))

def grp(s):
    if s == "turkish_irony": return "ironi"
    if s == "offenseval": return "offenseval"
    if s == "turkish_toxic:told": return "told"
    return "jigsaw_diger"
tv["kaynak_grup"] = tv["source"].map(grp)
votes = pd.to_numeric(tv["original_label"], errors="coerce")
def strat(r, v):
    g, l = r.kaynak_grup, r.label
    if g == "ironi" and l == 0:
        return "ironi_N_oy2+" if v >= 2 else "ironi_N_oy01"
    return f"{g}_{['N','A','O'][l]}"
tv["tabaka"] = [strat(r, v) for r, v in zip(tv.itertuples(), votes)]
def norm(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = re.sub(r"@\w+|https?://\S+|<url>", " ", s)
    s = re.sub(r"[^\wçğıöşü]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

hedef = {"ironi_O": 70, "ironi_N_oy2+": 50, "ironi_N_oy01": 30, "ironi_A": 20,
         "offenseval_N": 40, "offenseval_A": 40, "offenseval_O": 30,
         "told_N": 25, "told_A": 30, "told_O": 15,
         "jigsaw_diger_N": 15, "jigsaw_diger_A": 20, "jigsaw_diger_O": 15}
havuz = tv[~tv["id"].isin(seen) & ~tv["id"].isin(te["id"])].copy()
# test ile ayni veya yakin metinler (char 3-5 cos>=0.80) pilot havuzundan cikarilir
_hn = havuz["text"].map(lambda s: norm(s)); _tn = te["text"].map(lambda s: norm(s))
_v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([_hn, _tn]))
_mx = cosine_similarity(_v.transform(_hn), _v.transform(_tn)).max(axis=1)
_cik = (_mx >= 0.80) | _hn.isin(set(_tn)) | (_hn.str.len() < 3)
print("testle yakin/ayni oldugu icin havuzdan cikan:", int(_cik.sum()))
havuz = havuz[~_cik.values]
secim, kayit = [], []
for t, n in hedef.items():
    p = havuz[havuz["tabaka"] == t]
    k = min(n, len(p))
    idx = rng.choice(p.index.values, size=k, replace=False)
    secim.append(havuz.loc[idx]); kayit.append((t, len(tv[tv.tabaka == t]), len(p), k))
eksik = 400 - sum(k for *_, k in kayit)
pil = pd.concat(secim)
if eksik > 0:  # eksik kalan kotayi en buyuk tabakalardan rastgele doldur
    kalan = havuz[~havuz.index.isin(pil.index)]
    pil = pd.concat([pil, kalan.loc[rng.choice(kalan.index.values, size=eksik, replace=False)]])
print("eksik doldurma:", eksik)
tab = pd.DataFrame(kayit, columns=["tabaka", "toplam", "uygun_havuz", "secilen"])
tab["secim_olasiligi"] = tab.secilen / tab.uygun_havuz
print(tab.to_string(index=False))

# --- Kontroller ---
def norm(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = re.sub(r"@\w+|https?://\S+|<url>", " ", s)
    s = re.sub(r"[^\wçğıöşü]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()
pil["_n"] = pil["text"].map(norm); te_n = te["text"].map(norm)
kont = {}
kont["pilot_ornek"] = len(pil)
kont["yinelenen_id"] = int(pil["id"].duplicated().sum())
kont["yinelenen_metin_norm"] = int(pil["_n"].duplicated().sum())
kont["test_id_kesisim"] = int(pil["id"].isin(te["id"]).sum())
kont["test_metin_kesisim"] = int(pil["_n"].isin(set(te_n)).sum())
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1).fit(pd.concat([pil["_n"], te_n]))
S = cosine_similarity(vec.transform(pil["_n"]), vec.transform(te_n))
mx = S.max(axis=1)
kont["test_yakin_kopya_cos>=0.90"] = int((mx >= 0.90).sum())
kont["test_yakin_kopya_cos>=0.80"] = int((mx >= 0.80).sum())
Sp = cosine_similarity(vec.transform(pil["_n"])); np.fill_diagonal(Sp, 0)
kont["pilot_ici_yakin_kopya_cift_cos>=0.90"] = int((np.triu(Sp) >= 0.90).sum())
# baglam sizintisi: pilot metni test baglaminda / test metni pilot baglaminda (>=40 karakter)
tc = " || ".join(te["context"].dropna().map(norm)); pc = " || ".join(pil["context"].dropna().map(norm))
kont["pilot_metni_test_baglaminda"] = int(sum(1 for s in pil["_n"] if len(s) >= 40 and s in tc))
kont["test_metni_pilot_baglaminda"] = int(sum(1 for s in te_n if len(s) >= 40 and s in pc))
yk = pil[mx >= 0.80][["id"]].assign(max_cos=mx[mx >= 0.80])
print(json.dumps(kont, ensure_ascii=False, indent=1))

# --- Kor metin: PII maskeleme ve ironi hashtag temizligi ---
IRONI = re.compile(r"#\w*(ironi|irony|sarcas|sarkaz|ironik)\w*", re.I)
def temizle(s):
    if pd.isna(s) or str(s).strip() == "": return ""
    s = unicodedata.normalize("NFC", str(s))
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<EPOSTA>", s)
    s = re.sub(r"https?://\S+|www\.\S+", "<URL>", s)
    s = re.sub(r"(?<!\w)@\w+", "@USER", s)
    s = re.sub(r"(?<!\d)(\+?90[\s-]?)?0?\(?[2-5]\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)", "<TELEFON>", s)
    s = IRONI.sub(" ", s)
    return re.sub(r"[ \t]+", " ", s).strip()
pil = pil.sample(frac=1, random_state=SEED).reset_index(drop=True)
pil["pilot_id"] = [f"P{i:03d}" for i in range(1, len(pil) + 1)]
pil["metin"] = pil["text"].map(temizle); pil["baglam"] = pil["context"].map(temizle)
kont["ironi_hashtag_temizlenen"] = int((pil["text"].map(lambda s: bool(IRONI.search(str(s))))).sum())
kont["bos_metin_sonrasi"] = int((pil["metin"] == "").sum())

kor = pil[["pilot_id", "metin", "baglam"]].rename(columns={"pilot_id": "id"})
kor.to_csv(OUT + r"\girdi\pilot_kor_400.csv", index=False, encoding="utf-8-sig")
for i in range(4):  # ChatGPT icin 100'luk parcalar
    kor.iloc[i*100:(i+1)*100].to_csv(OUT + rf"\girdi\chatgpt_parca_{i+1}.csv", index=False, encoding="utf-8-sig")
# Gizli anahtar: kimlik eslemesi, kaynak, eski etiket, tabaka, agirlik. Etiketleme bitene kadar acilmaz.
gercek = pil["tabaka"].value_counts()
tab["secilen"] = tab["tabaka"].map(gercek).fillna(0).astype(int)
tab["secim_olasiligi"] = tab.secilen / tab.uygun_havuz
w = tab.set_index("tabaka")["secim_olasiligi"]
pil["secim_olasiligi"] = pil["tabaka"].map(w)
pil[["pilot_id", "id", "split_v1", "source", "kaynak_grup", "original_label", "label", "tabaka", "secim_olasiligi"]] \
    .rename(columns={"label": "etiket_v1"}).to_csv(OUT + r"\gizli\pilot_anahtar.csv", index=False, encoding="utf-8-sig")
tab.to_csv(OUT + r"\kontrol\tabaka_tablosu.csv", index=False, encoding="utf-8-sig")
yk.to_csv(OUT + r"\kontrol\test_yakin_kopyalar.csv", index=False, encoding="utf-8-sig")
pd.crosstab(pil["kaynak_grup"], pil["has_context"]).to_csv(OUT + r"\kontrol\kaynak_baglam_dagilimi.csv", encoding="utf-8-sig")
json.dump(kont, open(OUT + r"\kontrol\kontroller.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
h = hashlib.sha256(open(OUT + r"\girdi\pilot_kor_400.csv", "rb").read()).hexdigest()
print("kaynak x baglam:\n", pd.crosstab(pil["kaynak_grup"], pil["has_context"]))
print("ironi hashtag temizlenen:", kont["ironi_hashtag_temizlenen"], "bos metin:", kont["bos_metin_sonrasi"])
print("pilot_kor_400.csv sha256:", h)


