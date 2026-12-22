# Asama 1 egitim/dogrulama/test kumeleri. Test (421) donmus: yalniz son raporda kullanilir.
import sys, os, re, json, hashlib, unicodedata
import pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
sys.stdout.reconfigure(encoding="utf-8")
B = r"C:\Users\ASUS\Desktop\NLP_Denetim"; V2 = B + r"\v2"; O = V2 + r"\veri\asama1"
if os.path.exists(O): sys.exit("veri\\asama1 zaten var; uzerine yazilmaz")
os.makedirs(O)
oku = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
IRONI = re.compile(r"#\w*(ironi|irony|sarcas|sarkaz|ironik)\w*", re.I)
def temizle(s):
    s = unicodedata.normalize("NFC", str(s))
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<EPOSTA>", s); s = re.sub(r"https?://\S+|www\.\S+", "<URL>", s)
    s = re.sub(r"(?<!\w)@\w+", "@USER", s)
    s = re.sub(r"(?<!\d)(\+?90[\s-]?)?0?\(?[2-5]\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)", "<TELEFON>", s)
    return re.sub(r"[ \t]+", " ", IRONI.sub(" ", s)).strip()
# Egitim: asama 1 kabul + pilot C=Ch uzlasilari (insan denetimli 150 haric)
k = oku(V2 + r"\toplu\islenmis\asama1_kabul.csv")
tr = pd.DataFrame({"id": k["id"], "metin": k["metin"], "label": k["claude"], "kaynak": k["kaynak"], "etiket_kaynagi": "claude+" + k["ikinci_kaynak"], "ironi": k["ironi"]})
pu = oku(V2 + r"\pilot\islenmis\pilot_uc_etiketleyici_400.csv").rename(columns={"Unnamed: 0": "id"})
pi = oku(V2 + r"\pilot\islenmis\pilot_insan_denetimli_150_kalibrasyonlu.csv")
pk = oku(V2 + r"\pilot\girdi\pilot_kor_400.csv").set_index("id")
pc = oku(V2 + r"\pilot\ham\claude\claude_pilot.csv").set_index("id")
pu = pu[(pu["C"] == pu["Ch"]) & (pu["C"] != "-1") & ~pu["id"].isin(pi["id"])]
tr = pd.concat([tr, pd.DataFrame({"id": pu["id"], "metin": pk.loc[pu["id"], "metin"].values, "label": pu["C"].values,
                                  "kaynak": pu["kaynak"].values, "etiket_kaynagi": "claude+chatgpt_v2.1_pilot",
                                  "ironi": pc.loc[pu["id"], "ironi"].values})])
# Dogrulama: pilot 150 insan etiketi (kalibrasyonlu), -1 haric
va = pi[pi["H2"] != "-1"]
va = pd.DataFrame({"id": va["id"], "metin": pk.loc[va["id"], "metin"].values, "label": va["H2"].values, "kaynak": va["kaynak"].values,
                   "etiket_kaynagi": "insan_pilot_kalibrasyonlu", "ironi": va["H_ironi"].values, "agirlik": va["w400"].values})
# Test: 421 guncel etiket (347 iki LLM uzlasisi + 74 insan karari)
te0 = pd.read_csv(B + r"\girdi\teknik_paket\ml_checkpoint\test.csv")
gt = pd.read_csv(B + r"\etiketleme\guncel_test_etiketleri.csv")
te = te0[["id", "text"]].merge(gt[["id", "guncel_label", "etiket_kaynagi", "source"]], on="id")
te = pd.DataFrame({"id": "T" + te["id"].astype(str), "metin": te["text"].map(temizle), "label": te["guncel_label"].astype(str),
                   "kaynak": te["source"], "etiket_kaynagi": te["etiket_kaynagi"]})
kont = {"egitim": len(tr), "dogrulama": len(va), "test": len(te), "test_etiket_dagilimi": te["label"].value_counts().to_dict()}
te = te[te["label"].isin(["0", "1", "2"])]
# Sizinti: egitim icinden dogrulama/test'e yakin olanlari cikar
norm = lambda s: re.sub(r"\s+", " ", str(s).lower()).strip()
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([tr["metin"], va["metin"], te["metin"]]).map(norm))
T = vec.transform(tr["metin"].map(norm))
mv = cosine_similarity(T, vec.transform(va["metin"].map(norm))).max(axis=1)
mt = cosine_similarity(T, vec.transform(te["metin"].map(norm))).max(axis=1)
kont["egitimden_cikan_dogrulamaya_yakin"] = int((mv >= 0.80).sum()); kont["egitimden_cikan_teste_yakin"] = int((mt >= 0.80).sum())
tr = tr[(mv < 0.80) & (mt < 0.80)]
kont["dogrulama_teste_yakin"] = int((cosine_similarity(vec.transform(va["metin"].map(norm)), vec.transform(te["metin"].map(norm))).max(axis=1) >= 0.80).sum())
tr = tr.drop_duplicates("metin")
kont["egitim_son"] = len(tr); kont["egitim_dagilim"] = tr["label"].value_counts().to_dict()
kont["dogrulama_dagilim"] = va["label"].value_counts().to_dict(); kont["test_son"] = len(te); kont["test_dagilim"] = te["label"].value_counts().to_dict()
for ad, d in (("train", tr), ("validation", va), ("test", te)):
    d.to_csv(O + rf"\{ad}.csv", index=False, encoding="utf-8-sig")
    kont[f"sha256_{ad}"] = hashlib.sha256(open(O + rf"\{ad}.csv", "rb").read()).hexdigest()
json.dump(kont, open(O + r"\kontroller.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(kont, ensure_ascii=False))
