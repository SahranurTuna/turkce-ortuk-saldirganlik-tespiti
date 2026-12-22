# YouTube deneyi: ilk 150 etiketli YouTube yorumu egitime eklenir, YENI 150 yorum yalniz test.
# Ayar nihai modelle ayni (A1 train + ayrisan ortuk adaylari 0.5, CE lr 3e-5, bagLamsiz BERTurk, harf normalizasyonu yok), 3 seed.
# Secim kurali degismez: dogrulama (144 insan). Yeni YouTube testi yalniz raporlanir.
# Kullanim: python kod\37_youtube_egitim_deneyi.py <yeni_test.csv> [ilk150_revize.csv] [--kontrol]
import sys, os, re, json, time, glob, hashlib, unicodedata
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; O = V + r"\sonuclar\youtube_deney"; os.makedirs(O, exist_ok=True)
arg = [a for a in sys.argv[1:] if not a.startswith("--")]; KONTROL = "--kontrol" in sys.argv
YENI = arg[0]; ILK = arg[1] if len(arg) > 1 else V + r"\veri\youtube\youtube_insan_etiketleri_seed42_orijinal.csv"
IRONI = re.compile(r"#\w*(ironi|irony|sarcas|sarkaz|ironik)\w*", re.I)
def temizle(s):
    s = unicodedata.normalize("NFC", str(s)); s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<EPOSTA>", s); s = re.sub(r"https?://\S+|www\.\S+", "<URL>", s)
    s = re.sub(r"(?<!\w)@\w+", "@USER", s); s = re.sub(r"(?<!\d)(\+?90[\s-]?)?0?\(?[2-5]\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)", "<TELEFON>", s)
    return re.sub(r"[ \t]+", " ", IRONI.sub(" ", s)).strip()
def oku_yt(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig"); d.columns = [c.strip().lower() for c in d.columns]
    d = d.rename(columns={"text": "metin", "label": "etiket"})
    eks = {"id", "metin", "etiket"} - set(d.columns)
    if eks: sys.exit(f"{p}: eksik sutun {eks}")
    d["etiket"] = d.etiket.str.strip(); d["m"] = d.metin.map(temizle); return d
ilk, yeni = oku_yt(ILK), oku_yt(YENI)
k = {"ilk_dosya": ILK, "yeni_dosya": YENI, "sha256_yeni": hashlib.sha256(open(YENI, "rb").read()).hexdigest()}
for ad, d in (("ilk", ilk), ("yeni", yeni)):
    k[f"{ad}_n"] = len(d); k[f"{ad}_etiket"] = d.etiket.value_counts().to_dict()
    k[f"{ad}_gecersiz_etiket"] = int((~d.etiket.isin(["0", "1", "2", "-1"])).sum()); k[f"{ad}_bos"] = int((d.metin.str.strip() == "").sum())
    k[f"{ad}_yinelenen_metin"] = int(d.m.str.lower().duplicated().sum())
if "video_id" in ilk and "video_id" in yeni:
    ortak = set(ilk.video_id) & set(yeni.video_id); k["ortak_video"] = len(ortak); k["yeni_ortak_videodan_yorum"] = int(yeni.video_id.isin(ortak).sum())
if "comment_id" in ilk and "comment_id" in yeni: k["ortak_comment_id"] = len(set(ilk.comment_id) & set(yeni.comment_id))
tr = pd.read_csv(V + r"\veri\asama1\train.csv", dtype=str, keep_default_na=False)
va = pd.read_csv(V + r"\veri\asama1\validation.csv", dtype=str, keep_default_na=False)
te = pd.read_csv(V + r"\veri\asama1\test.csv", dtype=str, keep_default_na=False)
a = pd.read_csv(V + r"\sonuclar\klasik\egitim_ayrisan_listesi.csv", dtype=str, keep_default_na=False)
n = lambda s: re.sub(r"\s+", " ", str(s).lower()).strip()
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([tr.metin, a.metin, ilk.m, yeni.m, va.metin, te.metin]).map(n))
Y = vec.transform(yeni.m.map(n))
yak_ilk = cosine_similarity(Y, vec.transform(ilk.m.map(n))).max(1); yak_tr = cosine_similarity(Y, vec.transform(pd.concat([tr.metin, a.metin]).map(n))).max(1)
k["yeni_ilk150e_yakin_0.80"] = int((yak_ilk >= 0.80).sum()); k["yeni_egitime_yakin_0.80"] = int((yak_tr >= 0.80).sum())
I = vec.transform(ilk.m.map(n))
k["ilk150_dogr_test_yakin_0.80"] = int((np.maximum(cosine_similarity(I, vec.transform(va.metin.map(n))).max(1), cosine_similarity(I, vec.transform(te.metin.map(n))).max(1)) >= 0.80).sum())
print(json.dumps(k, ensure_ascii=False, indent=1))
sorun = [x for x in ("ilk_gecersiz_etiket", "yeni_gecersiz_etiket") if k[x]]
if sorun: sys.exit(f"gecersiz etiket var: {sorun}")
json.dump(k, open(O + r"\kontroller.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
if KONTROL: sys.exit(0)
# Yeni testten ilk150'ye / egitime cok yakin olanlar testten cikarilir (sizinti olmasin)
yeni = yeni[(yak_ilk < 0.80) & (yak_tr < 0.80) & (yeni.etiket != "-1")].reset_index(drop=True)
ilk_e = ilk[ilk.etiket != "-1"]
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, set_seed
MODEL = "dbmdz/bert-base-turkish-cased"; tok = AutoTokenizer.from_pretrained(MODEL)
d = pd.concat([pd.DataFrame({"metin": tr.metin, "label": tr.label, "w": 1.0}), pd.DataFrame({"metin": a.metin, "label": "2", "w": 0.5}),
               pd.DataFrame({"metin": ilk_e.m, "label": ilk_e.etiket, "w": 1.0})], ignore_index=True)
class DS(Dataset):
    def __init__(s, metin, y, w=None): s.e = tok(list(metin), truncation=True, max_length=256); s.y = [int(v) for v in y]; s.w = w
    def __len__(s): return len(s.y)
    def __getitem__(s, i):
        x = {**{kk: torch.tensor(v[i]) for kk, v in s.e.items()}, "labels": torch.tensor(s.y[i])}
        if s.w is not None: x["w"] = torch.tensor(s.w[i], dtype=torch.float)
        return x
class T2(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        y = inputs.pop("labels"); w = inputs.pop("w", None); out = model(**inputs)
        l = torch.nn.functional.cross_entropy(out.logits.float(), y, reduction="none")
        l = (l * w).sum() / w.sum() if w is not None else l.mean()
        return (l, out) if return_outputs else l
dtr = DS(d.metin, d.label, d.w.tolist()); dva = DS(va.metin, va.label); dte = DS(te.metin, te.label); dyt = DS(yeni.m, yeni.etiket)
cm_ = lambda ep: {"macro_f1": f1_score(ep.label_ids, ep.predictions.argmax(-1), average="macro")}
yv, yt, yy = va.label.astype(int).values, te.label.astype(int).values, yeni.etiket.astype(int).values
kv = pd.read_csv(V + r"\test_v22\test_v22_etiketler.csv", dtype=str).set_index("id"); kv = kv[kv.kabul == "True"]; yk = kv.C.astype(int).values
def m(y, p):
    pr, rc, f, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"macro_f1": round(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0), 4), "normal_f1": round(f[0], 4), "acik_f1": round(f[1], 4),
            "ortuk_f1": round(f[2], 4), "ortuk_p": round(pr[2], 4), "ortuk_r": round(rc[2], 4), "karisiklik": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}
def degerle(pv, pt, py):
    return {"dogrulama": m(yv, pv), "test421": m(yt, pt), "test_v22": m(yk, pd.Series(pt, index=te.id).loc[kv.index].values), "yt_yeni": m(yy, py)}
S = {"yeni_test_n": len(yeni), "yeni_test_dagilim": yeni.etiket.value_counts().to_dict(), "egitime_eklenen_yt": len(ilk_e), "nihai": {}, "yt_eklenmis": {}}
dev = "cuda"
for s in (42, 7, 2026):  # mevcut nihai modeller (kayitli)
    p = V + rf"\modeller\nihai_yok_norm0_s{s}"
    tk = AutoTokenizer.from_pretrained(p); mod = AutoModelForSequenceClassification.from_pretrained(p).to(dev).eval(); out = []
    with torch.no_grad():
        for L in (va.metin.tolist(), te.metin.tolist(), yeni.m.tolist()):
            r = []
            for i in range(0, len(L), 64):
                e = tk(L[i:i + 64], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev); r.append(mod(**e).logits.float().argmax(-1).cpu().numpy())
            out.append(np.concatenate(r))
    S["nihai"][s] = degerle(*out); del mod; torch.cuda.empty_cache()
for s in (42, 7, 2026):
    set_seed(s); t0 = time.time()
    mod = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3)
    args = TrainingArguments(V + r"\modeller\deney_gecici", per_device_train_batch_size=8, gradient_accumulation_steps=2, per_device_eval_batch_size=32,
                             learning_rate=3e-5, num_train_epochs=4, weight_decay=0.01, warmup_ratio=0.1, fp16=True, eval_strategy="epoch",
                             save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="macro_f1",
                             seed=s, report_to=[], logging_steps=100, remove_unused_columns=False)
    t = T2(model=mod, args=args, train_dataset=dtr, eval_dataset=dva, tokenizer=tok, compute_metrics=cm_); t.train()
    S["yt_eklenmis"][s] = degerle(*(t.predict(x).predictions.argmax(-1) for x in (dva, dte, dyt)))
    S["yt_eklenmis"][s]["dk"] = round((time.time() - t0) / 60, 1)
    json.dump(S, open(O + r"\sonuc.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(s, {kk: S["yt_eklenmis"][s][kk]["macro_f1"] for kk in ("dogrulama", "test421", "test_v22", "yt_yeni")}, flush=True)
    del t, mod; torch.cuda.empty_cache()
satir = ["| Model (3 seed) | Doğr. macro | Doğr. örtük | Test421 macro | Test421 örtük | v2.2 macro | v2.2 örtük | YT-yeni macro | YT-yeni örtük |", "|---|---|---|---|---|---|---|---|---|"]
for ad, g in (("Nihai (YouTube'suz)", S["nihai"]), ("YouTube 150 eklenmiş", S["yt_eklenmis"])):
    c = []
    for kume in ("dogrulama", "test421", "test_v22", "yt_yeni"):
        for o in ("macro_f1", "ortuk_f1"):
            v = [g[s][kume][o] for s in g]; c.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
    satir.append(f"| {ad} | " + " | ".join(c) + " |")
open(O + r"\sonuc_tablo.md", "w", encoding="utf-8").write("\n".join(satir)); print("\n".join(satir))
