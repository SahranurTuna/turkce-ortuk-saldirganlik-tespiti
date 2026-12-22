# Indirilenler'deki yeni_parca_NN_sonuc*.csv dosyalarini dogrular, ham klasore kopyalar, birlestirir.
import sys, glob, os, re, shutil
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
T = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2\toplu"; D = r"C:\Users\ASUS\Downloads"
H = T + r"\ham\chatgpt\yeni"; os.makedirs(H, exist_ok=True)
GEC = {"etiket": {"0", "1", "2", "-1"}, "ironi": {"var", "yok"}, "hedef": {"kisi", "grup", "kurum-politika", "yok"}, "baglam_gerekli": {"evet", "hayir"}}
hepsi = []; durum = {}
for n in range(1, 33):
    nn = f"{n:02d}"
    fs = sorted(glob.glob(D + rf"\yeni_parca_{nn}_sonuc*.csv") + glob.glob(D + rf"\chatgpt_yeni_parca_{nn}*.csv"), key=os.path.getmtime)
    if not fs: durum[nn] = "yok"; continue
    f = fs[-1]; shutil.copy(f, H + rf"\yeni_parca_{nn}_sonuc.csv")
    d = pd.read_csv(f, dtype=str, keep_default_na=False)
    d.columns = [c.strip().lower().replace("\ufeff", "") for c in d.columns]
    for c in d.columns: d[c] = d[c].astype(str).str.strip()
    for c in ("ironi", "hedef", "baglam_gerekli"):
        if c in d: d[c] = d[c].str.lower().str.replace("ı", "i")
    s = pd.read_csv(T + rf"\girdi\chatgpt_yeni\yeni_parca_{nn}.csv", dtype=str)
    sorun = []
    if set(d["id"]) != set(s["id"]): sorun.append(f"id eksik {len(set(s.id)-set(d.id))} fazla {len(set(d.id)-set(s.id))}")
    if d["id"].duplicated().any(): sorun.append("yinelenen")
    for c, v in GEC.items():
        if c not in d: sorun.append(f"{c} sutunu yok"); continue
        k = (~d[c].isin(v)).sum()
        if k: sorun.append(f"{c} gecersiz {k}")
    if "hedef" in d:
        k = ((d["etiket"] == "2") & ~d["hedef"].isin({"kisi", "grup"})).sum()
        if k: sorun.append(f"2-hedef tutarsiz {k}")
    durum[nn] = "; ".join(sorun) or "tamam"
    d["parca"] = nn; hepsi.append(d[d["id"].isin(s["id"])])
for k, v in durum.items(): print(k, v)
if hepsi:
    b = pd.concat(hepsi).drop_duplicates("id", keep="last")
    b.to_csv(T + r"\ham\chatgpt\chatgpt_yeni_birlesik.csv", index=False, encoding="utf-8-sig")
    print("birlesik", len(b), "/ 1597")

