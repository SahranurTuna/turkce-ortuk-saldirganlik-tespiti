# Asama 1 uzlasi: Claude (v2.2) + ikinci etiket. Mevcut veri: ortuk adaylarinda ChatGPT v2.2, digerlerinde eski v1 etiketi.
# Yeni veri: ChatGPT v2.2. Kabul: ayni etiket ve -1 degil. Ayrisan ve belirsiz ayri dosyalarda.
import sys, os, json
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
T = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2\toplu"; O = T + r"\islenmis"; os.makedirs(O, exist_ok=True)
oku = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
# mevcut
mk = oku(T + r"\gizli\mevcut_anahtar.csv").set_index("toplu_id")
mc = oku(T + r"\ham\claude\claude_mevcut.csv").set_index("id")
mo = oku(T + r"\ham\chatgpt\chatgpt_ortuk_313.csv"); mo.columns = [c.strip().lower().replace("\ufeff", "") for c in mo.columns]
mo = mo.drop_duplicates("id", keep="last").set_index("id")
m = mk.join(mc[["etiket", "ironi", "hedef", "baglam_gerekli"]])
m["ikinci"] = m["etiket_v1"]; m["ikinci_kaynak"] = "v1_eski_chatgpt"
m.loc[mo.index, "ikinci"] = mo["etiket"]; m.loc[mo.index, "ikinci_kaynak"] = "chatgpt_v2.2"
m["veri"] = "mevcut"; m["kaynak"] = m["source"]
# yeni
yk = oku(T + r"\gizli\yeni_anahtar.csv").set_index("id")
yc = oku(T + r"\ham\claude\claude_yeni.csv").set_index("id")
yh = oku(T + r"\ham\chatgpt\chatgpt_yeni_birlesik.csv").set_index("id")
y = yk.join(yc[["etiket", "ironi", "hedef", "baglam_gerekli"]]); y["ikinci"] = yh["etiket"]; y["ikinci_kaynak"] = "chatgpt_v2.2"; y["veri"] = "yeni"
a = pd.concat([m[["veri", "kaynak", "etiket", "ironi", "hedef", "baglam_gerekli", "ikinci", "ikinci_kaynak"]],
               y[["veri", "kaynak", "etiket", "ironi", "hedef", "baglam_gerekli", "ikinci", "ikinci_kaynak"]]])
a = a.rename(columns={"etiket": "claude"}).rename_axis("id")
assert a["claude"].notna().all() and a["ikinci"].notna().all(), "eksik etiket var"
a["durum"] = "ayrisan"
a.loc[(a["claude"] == a["ikinci"]) & (a["claude"] != "-1"), "durum"] = "kabul"
a.loc[(a["claude"] == "-1") | (a["ikinci"] == "-1"), "durum"] = "belirsiz"
kor = pd.concat([oku(T + r"\girdi\mevcut_kor.csv"), oku(T + r"\girdi\yeni_kor.csv")]).set_index("id")
a = a.join(kor)
for d in ("kabul", "ayrisan", "belirsiz"):
    a[a["durum"] == d].to_csv(O + rf"\asama1_{d}.csv", encoding="utf-8-sig")
oz = {"toplam": len(a), "durum": a["durum"].value_counts().to_dict(),
      "kabul_sinif": a.loc[a.durum == "kabul", "claude"].value_counts().to_dict(),
      "kabul_ironi_var_normal": int(((a.durum == "kabul") & (a.claude == "0") & (a.ironi == "var")).sum()),
      "veri_x_durum": pd.crosstab(a["veri"], a["durum"]).to_dict(),
      "ikinci_kaynak_x_durum": pd.crosstab(a["ikinci_kaynak"], a["durum"]).to_dict(),
      "kabul_orani_claude_sinifina_gore": a.groupby("claude")["durum"].apply(lambda s: round((s == "kabul").mean(), 3)).to_dict()}
json.dump(oz, open(O + r"\asama1_ozet.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(oz, ensure_ascii=False))
