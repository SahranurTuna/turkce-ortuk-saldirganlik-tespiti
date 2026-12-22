# Asama 1: mevcut egitim+dogrulama verisinden (pilot ve test haric) kor toplu etiketleme dosyasi.
# Orijinal dosyalar yalniz okunur. Cikti: v2\toplu\girdi\mevcut_kor.csv, v2\toplu\gizli\mevcut_anahtar.csv
import sys, re, json, hashlib, unicodedata, os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
sys.stdout.reconfigure(encoding="utf-8")
B = r"C:\Users\ASUS\Desktop\NLP_Denetim"; CK = B + r"\girdi\teknik_paket\ml_checkpoint"; OUT = B + r"\v2\toplu"
SEED = 20261219
for d in ("girdi", "gizli", "kontrol", r"ham\claude"): os.makedirs(OUT + "\\" + d, exist_ok=True)
if os.path.exists(OUT + r"\girdi\mevcut_kor.csv"): sys.exit("mevcut_kor.csv zaten var; uzerine yazilmaz.")
tr = pd.read_csv(CK + r"\train.csv").assign(split_v1="train"); va = pd.read_csv(CK + r"\validation.csv").assign(split_v1="validation")
te = pd.read_csv(CK + r"\test.csv")
pk = pd.read_csv(B + r"\v2\pilot\gizli\pilot_anahtar.csv")
df = pd.concat([tr, va], ignore_index=True)
kont = {"egitim_dogrulama": len(df)}
df = df[~df["id"].isin(pk["id"])]; kont["pilot_cikarildi"] = kont["egitim_dogrulama"] - len(df)
df = df[~df["id"].isin(te["id"])]
def norm(s): return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s)).lower()).strip()
df["_n"] = df["text"].map(norm); te_n = te["text"].map(norm)
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([df["_n"], te_n]))
mx = cosine_similarity(vec.transform(df["_n"]), vec.transform(te_n)).max(axis=1)
kont["test_yakin_kopya_cikarildi"] = int((mx >= 0.80).sum()); df = df[mx < 0.80]
n0 = len(df); df = df.drop_duplicates("_n"); kont["ic_tekrar_cikarildi"] = n0 - len(df)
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
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df["tid"] = [f"M{i:04d}" for i in range(1, len(df) + 1)]
df["metin"] = df["text"].map(temizle); df["baglam"] = df["context"].map(temizle)
df = df[df["metin"] != ""]; kont["toplam"] = len(df)
df[["tid", "metin", "baglam"]].rename(columns={"tid": "id"}).to_csv(OUT + r"\girdi\mevcut_kor.csv", index=False, encoding="utf-8-sig")
df[["tid", "id", "split_v1", "source", "label"]].rename(columns={"tid": "toplu_id", "label": "etiket_v1"}) \
    .to_csv(OUT + r"\gizli\mevcut_anahtar.csv", index=False, encoding="utf-8-sig")
kont["kaynak"] = df["source"].value_counts().to_dict()
kont["sha256_kor"] = hashlib.sha256(open(OUT + r"\girdi\mevcut_kor.csv", "rb").read()).hexdigest()
json.dump(kont, open(OUT + r"\kontrol\mevcut_kontroller.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(kont, ensure_ascii=False))
