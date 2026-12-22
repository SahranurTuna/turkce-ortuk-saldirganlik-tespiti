# Nihai model: karisiklik matrisi, sinif bazinda olcutler, hata ornekleri ve LIME aciklamalari.
# Secim sonuclar\nihai\secim.json'dan okunur (yalniz dogrulama ile yapilmis secim). Test burada yalniz raporlanir.
import sys, json, re, os
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
from lime.lime_text import LimeTextExplainer
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; O = V + r"\sonuclar\nihai"
S = json.load(open(O + r"\secim.json", encoding="utf-8"))
TEKRAR = re.compile(r"([^\W\d_])\1{2,}"); harf = lambda s: TEKRAR.sub(r"\1\1", s) if S["norm"] else s
AD = ["Normal", "Açık", "Örtük"]
te = pd.read_csv(V + r"\veri\asama1\test.csv", dtype=str, keep_default_na=False); te["metin_m"] = te.metin.map(harf)
va = pd.read_csv(V + r"\veri\asama1\validation.csv", dtype=str, keep_default_na=False); va["metin_m"] = va.metin.map(harf)
yt = te.label.astype(int).values; yv = va.label.astype(int).values
dev = "cuda" if torch.cuda.is_available() else "cpu"
def yukle(seed):
    p = V + rf"\modeller\nihai_{S['mod']}_norm{int(S['norm'])}_s{seed}"
    return AutoTokenizer.from_pretrained(p), AutoModelForSequenceClassification.from_pretrained(p).to(dev).eval()
@torch.no_grad()
def olas(tok, m, L, bs=64):
    out = []
    for i in range(0, len(L), bs):
        e = tok(list(L[i:i + bs]), truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
        out.append(torch.softmax(m(**e).logits.float(), -1).cpu().numpy())
    return np.vstack(out)
rap = {"secim": S, "seedler": {}}
P_te = {}
for s in S["seeds"]:
    tok, m = yukle(s); pt = olas(tok, m, te.metin_m.tolist()); pv = olas(tok, m, va.metin_m.tolist()); P_te[s] = pt
    rap["seedler"][s] = {"dogrulama_macro": f1_score(yv, pv.argmax(1), average="macro"), "test_macro": f1_score(yt, pt.argmax(1), average="macro"),
                         "test_ortuk": f1_score(yt, pt.argmax(1), labels=[2], average="macro")}
    del m; torch.cuda.empty_cache()
ds = S["dagitim_seed"]; p = P_te[ds].argmax(1)
pr, rc, f1, sup = precision_recall_fscore_support(yt, p, labels=[0, 1, 2], zero_division=0)
cm = confusion_matrix(yt, p, labels=[0, 1, 2])
satir = ["# Nihai model: test 421 ayrıntısı (dağıtım seed'i %d)" % ds, "",
         f"Seçim: {S['aciklama']}", "", "| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |", "|---|---|---|---|---|"]
satir += [f"| {AD[i]} | {pr[i]:.3f} | {rc[i]:.3f} | {f1[i]:.3f} | {sup[i]} |" for i in range(3)]
satir += ["", f"Macro F1: {f1_score(yt, p, average='macro'):.3f}", "", "| gerçek \\ tahmin | Normal | Açık | Örtük |", "|---|---|---|---|"]
satir += [f"| {AD[i]} | " + " | ".join(str(x) for x in cm[i]) + " |" for i in range(3)]
# Hata ornekleri: her hata turunden en emin 5 yanlis
te["tahmin"] = p; te["guven"] = P_te[ds].max(1)
hata = te[te.tahmin != yt].copy(); hata["gercek"] = hata.label.astype(int)
satir += ["", "## Hata örnekleri (her türden modelin en emin olduğu 5 hata)", ""]
for g in range(3):
    for t in range(3):
        h = hata[(hata.gercek == g) & (hata.tahmin == t)].sort_values("guven", ascending=False).head(5)
        if not len(h): continue
        satir += [f"### Gerçek {AD[g]} → tahmin {AD[t]} (toplam {int(((hata.gercek == g) & (hata.tahmin == t)).sum())})", ""]
        satir += [f"- ({r.etiket_kaynagi}, güven {r.guven:.2f}) {r.metin[:220]}" for r in h.itertuples()] + [""]
# LIME: dogru ve yanlis ortuk ornekler
tok, m = yukle(ds)
ex = LimeTextExplainer(class_names=AD, split_expression=r"\s+", bow=False, random_state=0)
fn = lambda L: olas(tok, m, L, bs=32)
dogru = te[(yt == 2) & (p == 2)].sort_values("guven", ascending=False).head(5)
yanlis = te[(yt == 2) & (p != 2)].sort_values("guven", ascending=False).head(5)
yanlis_poz = te[(yt != 2) & (p == 2)].sort_values("guven", ascending=False).head(3)
lime_kayit = []
satir += ["## LIME açıklamaları (örtük sınıfı için kelime katkıları; + örtüğe iter, − uzaklaştırır)", ""]
for baslik, grup in (("Doğru bilinen örtük örnekler", dogru), ("Kaçırılan örtük örnekler", yanlis), ("Yanlışlıkla örtük denen örnekler", yanlis_poz)):
    satir += [f"### {baslik}", ""]
    for r in grup.itertuples():
        e = ex.explain_instance(r.metin_m, fn, labels=(2,), num_features=8, num_samples=500)
        kat = e.as_list(label=2)
        lime_kayit.append({"id": r.id, "grup": baslik, "gercek": AD[int(r.label)], "tahmin": AD[int(r.tahmin)], "metin": r.metin, "katki": kat})
        satir += [f"- **{r.id}** gerçek {AD[int(r.label)]}, tahmin {AD[int(r.tahmin)]} ({r.guven:.2f}): {r.metin[:200]}",
                  "  - " + ", ".join(f"`{w}` {v:+.3f}" for w, v in kat), ""]
open(O + r"\nihai_test_ayrinti_lime.md", "w", encoding="utf-8").write("\n".join(satir))
json.dump({"rapor": rap, "lime": lime_kayit}, open(O + r"\nihai_lime.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
te[["id", "label", "tahmin", "guven", "etiket_kaynagi"]].to_csv(O + r"\nihai_test_tahmin.csv", index=False, encoding="utf-8-sig")
print("\n".join(satir[:30]))
