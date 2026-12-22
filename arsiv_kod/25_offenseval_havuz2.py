# Asama 2 (25): OffensEval-TR kullanilmamis ornekler, saldirgan agirlikli. 16 ile ayni yontem.
# Asama 1 yeni ornekler: mevcut kaynaklarin hic kullanilmamis gercek yorumlari (sentetik yok, yeni kaynak yok).
# Ortuk acisindan zengin havuzlar oncelikli. Ham kaynaklar yalniz okunur.
import sys, os, re, ast, json, hashlib, unicodedata
import pandas as pd, numpy as np, pyarrow as pa
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
sys.stdout.reconfigure(encoding="utf-8")
B = r"C:\Users\ASUS\Desktop\NLP_Denetim"; R = r"C:\Users\ASUS\Desktop\turkish-implicity-toxicity-nlp\data\raw"
OUT = B + r"\v2\toplu2"; SEED = 20261221; os.makedirs(OUT + r"\girdi", exist_ok=True); os.makedirs(OUT + r"\gizli", exist_ok=True); os.makedirs(OUT + r"\kontrol", exist_ok=True)
if os.path.exists(OUT + r"\girdi\yeni2_kor.csv"): sys.exit("yeni2_kor.csv zaten var; uzerine yazilmaz.")
KOTA = {"offenseval_OFF": 2000, "offenseval_NOT": 500}
norm = lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s)).lower()).strip()
def ar(p):
    with pa.memory_map(p) as s: return pa.ipc.open_stream(s).read_all().to_pandas()
ir = pd.DataFrame([ast.literal_eval(l) for l in open(R + r"\tr-irony.jsonl", encoding="utf-8") if l.strip()])
ir["oy"] = ir["annotations"].map(lambda a: sum(bool(v) for v in a.values()))
ir = pd.DataFrame({"kid": "irony:" + ir["id"].astype(str), "text": ir["text"],
                   "context": ir["text_ctx"].map(lambda x: " || ".join(x) if isinstance(x, list) else ""),
                   "tabaka": np.where(ir["oy"] >= 1, "ironi_oy1+", "ironi_oy0"), "kaynak": "turkish_irony", "orj": ir["oy"].astype(str)})
o = ar(R + r"\offenseval2020_tr\train\data-00000-of-00001.arrow").reset_index()
o = pd.DataFrame({"kid": "offenseval_train:" + o["index"].astype(str), "text": o["text"], "context": "",
                  "tabaka": np.where(o["label"] == 1, "offenseval_OFF", "offenseval_NOT"), "kaynak": "offenseval", "orj": o["label"].astype(str)})
t = ar(R + r"\turkish_toxic\train\data-00000-of-00001.arrow").reset_index()
t = t[t["source"].astype(str).str.lower().str.contains("told")]
t = pd.DataFrame({"kid": "toxic_train:" + t["index"].astype(str), "text": t["text"], "context": "",
                  "tabaka": np.where(t["is_toxic"].astype(int) == 1, "told_toksik", "told_temiz"), "kaynak": "turkish_toxic:told", "orj": t["target"].astype(str)})
h = o.copy()
h["_n"] = h["text"].map(norm); h = h[h["_n"].str.len() >= 15]
kont = {"ham_havuz": len(h)}
# Kullanilmis her seyi cikar: 3000'lik etiketleme dosyasi (train/val/test hepsi buradan) + aday dosyasi
ck = B + r"\girdi\teknik_paket\ml_checkpoint"; V = B + r"\girdi\veri_paketi\veri"
kul = pd.concat([pd.read_csv(V + r"\labeling_final_3000.csv")["text"], pd.read_csv(V + r"\labeling_candidates.csv")["text"]]
                + [pd.read_csv(ck + rf"\{x}.csv")["text"] for x in ("train", "validation", "test")]
                + [pd.read_csv(B + rf"\v2\{f}", dtype=str, keep_default_na=False)["metin"] for f in (r"toplu\girdi\mevcut_kor.csv", r"toplu\girdi\yeni_kor.csv", r"pilot\girdi\pilot_kor_400.csv")]).map(norm)
h = h[~h["_n"].isin(set(kul))].drop_duplicates("_n"); kont["kullanilmamis_tekil"] = len(h)
h = h.sample(frac=1, random_state=SEED)
sec = pd.concat([h[h["tabaka"] == k].head(n * 2) for k, n in KOTA.items()])  # yakin kopya elemesi icin pay
te = pd.read_csv(ck + r"\test.csv")["text"].map(norm); mev = kul
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([sec["_n"], mev]))
S = vec.transform(sec["_n"])
mx_t = cosine_similarity(S, vec.transform(te)).max(axis=1); mx_m = cosine_similarity(S, vec.transform(mev)).max(axis=1)
kont["test_yakin_elendi"] = int((mx_t >= 0.80).sum()); kont["mevcut_yakin_elendi"] = int(((mx_m >= 0.80) & (mx_t < 0.80)).sum())
sec = sec[(mx_t < 0.80) & (mx_m < 0.80)]
SI = cosine_similarity(vec.transform(sec["_n"])); np.fill_diagonal(SI, 0)
tut = []; at = set()
for i in range(len(sec)):
    if i in at: continue
    tut.append(i); at.update(np.where(SI[i] >= 0.80)[0])
sec = sec.iloc[tut]
sec = pd.concat([sec[sec["tabaka"] == k].head(n) for k, n in KOTA.items()])
kont["secilen"] = sec["tabaka"].value_counts().to_dict(); kont["toplam"] = len(sec)
IRONI = re.compile(r"#\w*(ironi|irony|sarcas|sarkaz|ironik)\w*", re.I)
def temizle(s):
    if pd.isna(s) or str(s).strip() == "": return ""
    s = unicodedata.normalize("NFC", str(s))
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<EPOSTA>", s); s = re.sub(r"https?://\S+|www\.\S+", "<URL>", s)
    s = re.sub(r"(?<!\w)@\w+", "@USER", s)
    s = re.sub(r"(?<!\d)(\+?90[\s-]?)?0?\(?[2-5]\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)", "<TELEFON>", s)
    return re.sub(r"[ \t]+", " ", IRONI.sub(" ", s)).strip()
sec = sec.sample(frac=1, random_state=SEED).reset_index(drop=True)
sec["id"] = [f"Z{i:04d}" for i in range(1, len(sec) + 1)]
sec["metin"] = sec["text"].map(temizle); sec["baglam"] = sec["context"].map(temizle)
sec[["id", "metin", "baglam"]].to_csv(OUT + r"\girdi\yeni2_kor.csv", index=False, encoding="utf-8-sig")
sec[["id", "kid", "kaynak", "tabaka", "orj"]].to_csv(OUT + r"\gizli\yeni2_anahtar.csv", index=False, encoding="utf-8-sig")
os.makedirs(OUT + r"\girdi\chatgpt_yeni2", exist_ok=True)
for i in range(0, len(sec), 50):
    sec.iloc[i:i + 50][["id", "metin", "baglam"]].to_csv(OUT + rf"\girdi\chatgpt_yeni2\yeni2_parca_{i // 50 + 1:02d}.csv", index=False, encoding="utf-8-sig")
kont["sha256_kor"] = hashlib.sha256(open(OUT + r"\girdi\yeni2_kor.csv", "rb").read()).hexdigest()
json.dump(kont, open(OUT + r"\kontrol\yeni2_kontroller.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(kont, ensure_ascii=False))


