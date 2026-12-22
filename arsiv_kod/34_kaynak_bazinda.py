# Nihai model (3 seed ort.) ve eski model: test 421'de kaynak bazinda sonuc. Salt okunur.
import sys, glob, numpy as np, pandas as pd
from sklearn.metrics import f1_score
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"
te = pd.read_csv(V + r"\veri\asama1\test.csv", dtype=str); yt = te.label.astype(int).values
src = te.kaynak.str.replace("turkish_toxic:", "").str.replace("turkish_irony", "ironi")
P = [np.load(x).argmax(1) for x in sorted(glob.glob(V + r"\sonuclar\asama1_deney\nihai_yok_norm0_s*_test_KAPALI.npy"))]
fp = pd.read_csv(V + r"\..\girdi\teknik_paket\egitim_sonuclari\final_test_predictions.csv")[["id", "prediction"]]
fp["id"] = "T" + fp.id.astype(str); po = fp.set_index("id").loc[te.id, "prediction"].astype(int).values
F = lambda y, p, l: f1_score(y, p, labels=l, average="macro", zero_division=0)
print("| Kaynak | n (0/1/2) | Nihai macro F1 | Nihai örtük F1 | Eski model macro F1 | Eski model örtük F1 |")
print("|---|---|---|---|---|---|")
for s in ["ironi", "offenseval", "told", "jigsaw"]:
    mk = (src == s).values; y = yt[mk]; c = np.bincount(y, minlength=3)
    mf = np.mean([F(y, p[mk], [0, 1, 2]) for p in P]); of = np.mean([F(y, p[mk], [2]) for p in P])
    print(f"| {s} | {mk.sum()} ({c[0]}/{c[1]}/{c[2]}) | {mf:.3f} | {of:.3f} | {F(y, po[mk], [0, 1, 2]):.3f} | {F(y, po[mk], [2]):.3f} |")
