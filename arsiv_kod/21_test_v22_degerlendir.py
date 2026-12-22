# Test v2.2 kontrolu: ChatGPT parcalarini dogrula, Claude ile uzlasi kur, eski ve yeni modeli bu etiketlerde karsilastir.
import sys, glob, os, shutil, json
import pandas as pd, numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support
sys.stdout.reconfigure(encoding="utf-8")
B = r"C:\Users\ASUS\Desktop\NLP_Denetim"; T = B + r"\v2\test_v22"
for n in range(1, 10):
    fs = sorted(glob.glob(rf"C:\Users\ASUS\Downloads\*test_parca_{n:02d}*.csv"), key=os.path.getmtime)
    if fs: shutil.copy(fs[-1], T + rf"\ham\chatgpt\test_parca_{n:02d}_sonuc.csv")
hs = []
for f in sorted(glob.glob(T + r"\ham\chatgpt\test_parca_*_sonuc.csv")):
    d = pd.read_csv(f, dtype=str, keep_default_na=False); d.columns = [c.strip().lower().replace("\ufeff", "") for c in d.columns]
    hs.append(d)
ch = pd.concat(hs).drop_duplicates("id", keep="last") if hs else pd.DataFrame(columns=["id", "etiket"])
kor = pd.read_csv(T + r"\girdi\test_kor.csv", dtype=str)
eks = sorted(set(kor["id"]) - set(ch["id"])); gec = (~ch["etiket"].isin(["0", "1", "2", "-1"])).sum()
print("ChatGPT parcalari", len(hs), "satir", len(ch), "eksik", len(eks), "gecersiz", gec)
if eks or gec: sys.exit("ChatGPT tamamlanmadan degerlendirme yapilmaz")
c = pd.read_csv(T + r"\ham\claude\claude_test.csv", dtype=str).set_index("id")["etiket"]
ch = ch.set_index("id")["etiket"]
a = pd.DataFrame({"C": c, "Ch": ch}).loc[kor["id"]]
a["kabul"] = (a.C == a.Ch) & (a.C != "-1")
te = pd.read_csv(B + r"\v2\veri\asama1\test.csv", dtype=str).set_index("id")
a["eski_test"] = te.loc[a.index, "label"]; a["eski_kaynak"] = te.loc[a.index, "etiket_kaynagi"]
fp = pd.read_csv(B + r"\girdi\teknik_paket\egitim_sonuclari\final_test_predictions.csv")[["id", "prediction"]]
fp["id"] = "T" + fp["id"].astype(str); a["eski_model"] = fp.set_index("id").loc[a.index, "prediction"].astype(int)
for s in (42, 7, 2026):
    p = pd.read_csv(B + rf"\v2\sonuclar\asama1\test_tahmin_seed{s}.csv", dtype={"id": str}).set_index("id")
    a[f"yeni_{s}"] = p.loc[a.index, "tahmin"].astype(int)
a.to_csv(T + r"\test_v22_etiketler.csv", encoding="utf-8-sig")
rap = {"kabul": int(a.kabul.sum()), "ayrisan_veya_belirsiz": int((~a.kabul).sum()), "uzlasi_dagilim": a.loc[a.kabul, "C"].value_counts().to_dict(),
       "eski_test_ile_uyum_kabulde": round(float((a.loc[a.kabul, "C"] == a.loc[a.kabul, "eski_test"]).mean()), 3),
       "gecis_eski_to_v22": pd.crosstab(a.loc[a.kabul, "eski_test"], a.loc[a.kabul, "C"]).to_dict()}
k = a[a.kabul]; y = k["C"].astype(int)
def m(p):
    pr, rc, f, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"macro_f1": round(f1_score(y, p, average="macro", labels=[0, 1, 2]), 3), "ortuk_f1": round(f[2], 3), "ortuk_p": round(pr[2], 3), "ortuk_r": round(rc[2], 3), "acik_f1": round(f[1], 3), "normal_f1": round(f[0], 3)}
rap["eski_model"] = m(k["eski_model"])
yy = [m(k[f"yeni_{s}"]) for s in (42, 7, 2026)]
rap["yeni_model_seedler"] = yy
rap["yeni_model_ort"] = {x: f"{np.mean([r[x] for r in yy]):.3f} ± {np.std([r[x] for r in yy]):.3f}" for x in yy[0]}
json.dump(rap, open(T + r"\test_v22_rapor.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(rap, ensure_ascii=False, indent=1))
