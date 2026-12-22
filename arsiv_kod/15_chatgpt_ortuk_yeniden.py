# Mevcut veride Claude'un (v2.2) ya da eski etiketin (v1) ortuk dedigi ornekler -> ChatGPT'ye rehber v2.2 ile yeniden sorulur.
# ChatGPT dosyasinda yalniz id, metin, baglam; hangi etiketleyicinin ne dedigi yazmaz.
import sys, os
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
T = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2\toplu"
O = T + r"\girdi\chatgpt_ortuk"
if os.path.exists(O): sys.exit("klasor zaten var; uzerine yazilmaz")
os.makedirs(O)
k = pd.read_csv(T + r"\girdi\mevcut_kor.csv", keep_default_na=False)
m = pd.read_csv(T + r"\gizli\mevcut_anahtar.csv", dtype=str)
c = pd.read_csv(T + r"\ham\claude\claude_mevcut.csv", dtype=str)
d = m.merge(c[["id", "etiket"]], left_on="toplu_id", right_on="id")
sec = d.loc[(d["etiket"] == "2") | (d["etiket_v1"] == "2"), "toplu_id"]
s = k[k["id"].isin(sec)].sample(frac=1, random_state=20261219).reset_index(drop=True)
for i in range(0, len(s), 50):
    s.iloc[i:i + 50].to_csv(O + rf"\ortuk_parca_{i // 50 + 1:02d}.csv", index=False, encoding="utf-8-sig")
print(len(s), "ornek,", (len(s) + 49) // 50, "parca")
