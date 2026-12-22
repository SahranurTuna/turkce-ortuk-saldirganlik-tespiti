# Asama 2: ChatGPT yeni2 parcalari (01-30) dogrula/birlestir, Claude ile uzlasi, veri\asama2 egitim kumesi. Var olan dosyalar uzerine yazilmaz.
import sys, os, re, glob, shutil, json, hashlib
import pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; T = V + r"\toplu2"; O = V + r"\veri\asama2"
if os.path.exists(O): sys.exit("veri\\asama2 zaten var")
os.makedirs(T + r"\ham\chatgpt\yeni2", exist_ok=True)
kor = pd.read_csv(T + r"\girdi\yeni2_kor.csv", dtype=str, keep_default_na=False).set_index("id")
hs, sorun = [], []
for n in range(1, 31):
    fs = sorted(glob.glob(rf"C:\Users\ASUS\Downloads\*yeni2_parca_{n:02d}*.csv"), key=os.path.getmtime)
    if not fs: sorun.append(f"parca {n:02d} yok"); continue
    hd = T + rf"\ham\chatgpt\yeni2\yeni2_parca_{n:02d}_sonuc.csv"; shutil.copy(fs[-1], hd)
    d = pd.read_csv(hd, dtype=str, keep_default_na=False); d.columns = [c.strip().lower().replace("\ufeff", "") for c in d.columns]
    bek = set(pd.read_csv(T + rf"\girdi\chatgpt_yeni2\yeni2_parca_{n:02d}.csv", dtype=str)["id"])
    if set(d["id"]) != bek: sorun.append(f"parca {n:02d} id uyusmuyor: eksik {len(bek - set(d['id']))} fazla {len(set(d['id']) - bek)}")
    hs.append(d)
ch = pd.concat(hs).drop_duplicates("id", keep="last")
gec = ch[~ch["etiket"].isin(["0", "1", "2", "-1"])]
if len(gec): sorun.append(f"gecersiz etiket {len(gec)}")
print("ChatGPT", len(ch), "sorun", sorun)
if sorun: sys.exit("sorunlar duzeltilmeden devam edilmez")
ch.to_csv(T + r"\ham\chatgpt\chatgpt_yeni2_birlesik.csv", index=False, encoding="utf-8-sig")
c = pd.read_csv(T + r"\ham\claude\claude_yeni2.csv", dtype=str, keep_default_na=False).set_index("id")
a = pd.DataFrame({"claude": c["etiket"], "ironi": c["ironi"], "chatgpt": ch.set_index("id")["etiket"]}).dropna(subset=["chatgpt"])
a["metin"] = kor.loc[a.index, "metin"]
k = pd.read_csv(T + r"\gizli\yeni2_anahtar.csv", dtype=str).set_index("id"); a["tabaka"] = k.loc[a.index, "tabaka"]
a["kabul"] = (a.claude == a.chatgpt) & (a.claude != "-1")
oz = {"n": len(a), "kabul": int(a.kabul.sum()), "kabul_dagilim": a[a.kabul].claude.value_counts().to_dict(),
      "claude_sinif_kabul_orani": {s: round(float(a[a.claude == s].kabul.mean()), 3) for s in ["0", "1", "2"]},
      "chatgpt_dagilim": a.chatgpt.value_counts().to_dict(), "capraz": pd.crosstab(a.claude, a.chatgpt).to_dict(),
      "kabul_ortuk_tabaka": a[a.kabul & (a.claude == "2")].tabaka.value_counts().to_dict()}
a.to_csv(T + r"\asama2_uzlasi.csv", encoding="utf-8-sig")
# Egitim: asama1 train + yeni kabul; sizinti kontrolu dogrulama/test ile
D1 = V + r"\veri\asama1"; tr1 = pd.read_csv(D1 + r"\train.csv", dtype=str, keep_default_na=False)
va = pd.read_csv(D1 + r"\validation.csv", dtype=str, keep_default_na=False); te = pd.read_csv(D1 + r"\test.csv", dtype=str, keep_default_na=False)
yk = a[a.kabul].reset_index().rename(columns={"index": "id"})
yk = pd.DataFrame({"id": yk["id"], "metin": yk["metin"], "label": yk["claude"], "kaynak": "offenseval", "etiket_kaynagi": "claude+chatgpt_v2.2_asama2", "ironi": yk["ironi"]})
ay = a[~a.kabul & ((a.claude == "2") | (a.chatgpt == "2"))].reset_index().rename(columns={"index": "id"})
norm = lambda s: re.sub(r"\s+", " ", str(s).lower()).strip()
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([yk.metin, ay.metin, va.metin, te.metin, tr1.metin]).map(norm))
def yakin(x):
    X = vec.transform(x.map(norm))
    return np.maximum(cosine_similarity(X, vec.transform(va.metin.map(norm))).max(1), cosine_similarity(X, vec.transform(te.metin.map(norm))).max(1)) >= 0.80
oz["yeni_kabul_sizinti_elenen"] = int(yakin(yk.metin).sum()); yk = yk[~yakin(yk.metin)]
ay = ay[~yakin(ay.metin)]
tr = pd.concat([tr1, yk]).drop_duplicates("metin")
oz["egitim"] = len(tr); oz["egitim_dagilim"] = tr.label.value_counts().to_dict(); oz["ayrisan_ortuk_aday_yeni"] = len(ay)
os.makedirs(O)
tr.to_csv(O + r"\train.csv", index=False, encoding="utf-8-sig")
ay[["id", "metin"]].to_csv(O + r"\ayrisan_ortuk_aday_asama2.csv", index=False, encoding="utf-8-sig")
oz["sha256_train"] = hashlib.sha256(open(O + r"\train.csv", "rb").read()).hexdigest()
json.dump(oz, open(O + r"\kontroller.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(oz, ensure_ascii=False))
