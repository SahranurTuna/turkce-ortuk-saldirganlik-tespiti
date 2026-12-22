# Tum model deneylerinin sayisal ozeti (salt okunur). Secim onceden yalniz dogrulama ile yapildi; test sutunlari yalniz raporlama icindir.
import sys, glob, json
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; B = r"C:\Users\ASUS\Desktop\NLP_Denetim"; X = V + r"\sonuclar\asama1_deney"
va = pd.read_csv(V + r"\veri\asama1\validation.csv", dtype=str); yv = va.label.astype(int).values
te = pd.read_csv(V + r"\veri\asama1\test.csv", dtype=str); yt = te.label.astype(int).values
k = pd.read_csv(V + r"\test_v22\test_v22_etiketler.csv", dtype=str).set_index("id"); k = k[k.kabul == "True"]; yk = k.C.astype(int).values
f = lambda y, p: (f1_score(y, p, average="macro"), f1_score(y, p, labels=[2], average="macro"))
def satir(ad, pv, pt):
    r = []
    for a, b in zip(pv, pt):
        ps = pd.Series(b, index=te.id).loc[k.index].values
        r.append([*f(yv, a), *f(yt, b), *f(yk, ps)])
    m, s = np.mean(r, 0), np.std(r, 0)
    return [ad, len(r)] + [f"{m[i]:.3f} ± {s[i]:.3f}" if len(r) > 1 else f"{m[i]:.3f}" for i in range(6)]
rows = []
# Ilk asama 1 egitimi (seed 42/7/2026): dogrulama tahminleri kayitli degil, sonuclar.json'dan
r1 = json.load(open(V + r"\sonuclar\asama1\sonuclar.json"))
pt1 = [pd.read_csv(V + rf"\sonuclar\asama1\test_tahmin_seed{s}.csv", dtype={"id": str}).set_index("id").loc[te.id, "tahmin"].values for s in (42, 7, 2026)]
rr = [[r1[s]["dogrulama"]["macro_f1"], r1[s]["dogrulama"]["ortuk_f1"], *f(yt, p), *f(yk, pd.Series(p, index=te.id).loc[k.index].values)] for s, p in zip(("42", "7", "2026"), pt1)]
m, sd = np.mean(rr, 0), np.std(rr, 0)
rows.append(["A1 ilk BERTurk (CE, lr 2e-5)", 3] + [f"{m[i]:.3f} ± {sd[i]:.3f}" for i in range(6)])
ADLAR = {"ce_lr2e-05": "A1 CE lr 2e-5 (deney tekrarı)", "ce_lr3e-05": "A1 CE lr 3e-5", "agirlikli_lr2e-05": "A1 sınıf ağırlıklı lr 2e-5",
         "agirlikli_lr3e-05": "A1 sınıf ağırlıklı lr 3e-5", "focal_lr2e-05": "A1 focal lr 2e-5", "focal_lr3e-05": "A1 focal lr 3e-5",
         "ayrisan0.3_ce_lr3e-05": "A1 + ayrışan örtük adayı (w 0.3)", "ayrisan0.5_ce_lr3e-05": "A1 + ayrışan örtük adayı (w 0.5) [SEÇİLEN]",
         "asama2_ayrisan0.0_ce_lr3e-05": "A2 (+1.222 OffensEval)", "asama2_ayrisan0.5_ce_lr3e-05": "A2 + ayrışan örtük adayı (w 0.5)"}
for p, ad in ADLAR.items():
    fs = sorted(glob.glob(X + rf"\{p}_s*_dogrulama.npy"))
    if not fs: continue
    pv = [np.load(x).argmax(1) for x in fs]; pt = [np.load(x.replace("_dogrulama", "_test_KAPALI")).argmax(1) for x in fs]
    rows.append(satir(ad, pv, pt))
fp = pd.read_csv(B + r"\girdi\teknik_paket\egitim_sonuclari\final_test_predictions.csv")[["id", "prediction"]]
fp["id"] = "T" + fp["id"].astype(str); po = fp.set_index("id").loc[te.id, "prediction"].astype(int).values
rows.append(["Eski nihai model (v1)", 1, "–", "–", *[f"{x:.3f}" for x in f(yt, po)], *[f"{x:.3f}" for x in f(yk, pd.Series(po, index=te.id).loc[k.index].values)]])
T = pd.DataFrame(rows, columns=["Model", "Seed", "Doğr. macro F1", "Doğr. örtük F1", "Test421 macro F1", "Test421 örtük F1", "Test v2.2 macro F1", "Test v2.2 örtük F1"])
# Secilen model ayrintisi
fs = sorted(glob.glob(X + r"\ayrisan0.5_ce_lr3e-05_s*_dogrulama.npy"))
det = []
for ad, y, getp in (("Doğrulama (144)", yv, lambda x: np.load(x).argmax(1)), ("Test 421", yt, lambda x: np.load(x.replace("_dogrulama", "_test_KAPALI")).argmax(1))):
    P = [getp(x) for x in fs]; prf = np.mean([precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)[:3] for p in P], 0)
    cm = np.sum([confusion_matrix(y, p, labels=[0, 1, 2]) for p in P], 0) / len(P)
    det.append((ad, prf, cm))
print(T.to_markdown(index=False))
for ad, prf, cm in det:
    print(f"\n{ad}:"); print(pd.DataFrame(prf.T, index=["Normal", "Açık", "Örtük"], columns=["Kesinlik", "Duyarlılık", "F1"]).round(3).to_markdown())
    print(pd.DataFrame(cm.round(1), index=["gerçek Normal", "gerçek Açık", "gerçek Örtük"], columns=["tahmin Normal", "tahmin Açık", "tahmin Örtük"]).to_markdown())
