# (31) Nihai model egitimi ve kaydi: kod\29 ile ayni, ek olarak NORM=1 ise asiri harf tekrari (3+ ayni harf -> 2) normallestirmesi ve model kaydi.
# Kullanim: python kod\31_nihai_egit.py <yok|sinif|sinif_pay> <0|1> 42 7 2026
# Kaynak dengeleme deneyi. Taban: secilen model (A1 train + ayrisan ortuk adaylari w0.5, CE lr 3e-5, bagLamsiz BERTurk).
# Mod "sinif": w = P(sinif) / P(sinif | kaynak) -> her kaynakta sinif dagilimi genel dagilima esitlenir (kaynak sinif ipucu olmaz).
# Mod "sinif_pay": ayrica her kaynagin toplam agirligi esitlenir (karekok yumusatma). Agirliklar [0.25, 4] ile kirpilir, ortalama 1'e olceklenir.
# Kullanim: python kod\29_kaynak_dengeleme.py sinif 42 7 2026. Secim yalniz dogrulama; test logitleri kaydedilir, burada degerlendirilmez.
import sys, os, json, time, re
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, set_seed
from sklearn.metrics import f1_score, recall_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; D = V + r"\veri\asama1"; R = V + r"\sonuclar\asama1_deney"
MOD = sys.argv[1]; NORM = sys.argv[2] == "1"; SEEDS = [int(s) for s in sys.argv[3:]]
TEKRAR = re.compile(r"([^\W\d_])\1{2,}"); harf = lambda s: TEKRAR.sub(r"\1\1", s) if NORM else s
MODEL = "dbmdz/bert-base-turkish-cased"; tok = AutoTokenizer.from_pretrained(MODEL)
oku = lambda a: pd.read_csv(D + rf"\{a}.csv", dtype=str, keep_default_na=False)
tr, va, te = oku("train"), oku("validation"), oku("test")
for _d in (tr, va, te): _d["metin"] = _d["metin"].map(harf)
def kay(s):
    s = str(s).lower()
    for k, ad in (("iron", "ironi"), ("offens", "offenseval"), ("told", "told"), ("jigsaw", "jigsaw"), ("bully", "zorbalik")):
        if k in s: return ad
    return "diger"
a = pd.read_csv(V + r"\toplu\islenmis\asama1_ayrisan.csv", dtype=str, keep_default_na=False)
a = a[(a.claude == "2") | (a.ikinci == "2")].copy(); a["metin"] = a["metin"].map(harf)
norm = lambda s: re.sub(r"\s+", " ", str(s).lower()).strip()
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([a.metin, va.metin, te.metin, tr.metin]).map(norm))
A = vec.transform(a.metin.map(norm))
yak = np.maximum(cosine_similarity(A, vec.transform(va.metin.map(norm))).max(1), cosine_similarity(A, vec.transform(te.metin.map(norm))).max(1))
a = a[(yak < 0.80) & ~a.metin.isin(tr.metin)]
d = pd.concat([pd.DataFrame({"metin": tr.metin, "label": tr.label, "kaynak": tr.kaynak.map(kay), "w0": 1.0}),
               pd.DataFrame({"metin": a.metin, "label": "2", "kaynak": a.kaynak.map(kay), "w0": 0.5})], ignore_index=True)
pc = d.groupby("label").w0.sum() / d.w0.sum()
pcs = d.groupby(["kaynak", "label"]).w0.sum() / d.groupby("kaynak").w0.sum().reindex(d.groupby(["kaynak", "label"]).w0.sum().index.get_level_values(0)).values
d["w"] = d.w0 * [pc[l] / pcs[(k, l)] for k, l in zip(d.kaynak, d.label)] if MOD != "yok" else d.w0
if MOD == "sinif_pay":
    top = d.groupby("kaynak").w.sum(); hedef = np.sqrt(top) / np.sqrt(top).sum() * top.sum()
    d["w"] = d.w * d.kaynak.map(hedef / top)
if MOD != "yok": d["w"] = d.w.clip(0.25, 4); d["w"] = d.w / d.w.mean()
ozet_w = d.groupby(["kaynak", "label"]).agg(n=("w", "size"), w_toplam=("w", "sum")).round(1)
print(MOD, "toplam", len(d)); print(ozet_w.to_string(), flush=True)
class DS(Dataset):
    def __init__(s, d, w=None): s.e = tok(list(d["metin"]), truncation=True, max_length=256); s.y = d["label"].astype(int).tolist(); s.w = w
    def __len__(s): return len(s.y)
    def __getitem__(s, i):
        x = {**{k: torch.tensor(v[i]) for k, v in s.e.items()}, "labels": torch.tensor(s.y[i])}
        if s.w is not None: x["w"] = torch.tensor(s.w[i], dtype=torch.float)
        return x
class T2(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        y = inputs.pop("labels"); w = inputs.pop("w", None); out = model(**inputs)
        l = torch.nn.functional.cross_entropy(out.logits.float(), y, reduction="none")
        l = (l * w).sum() / w.sum() if w is not None else l.mean()
        return (l, out) if return_outputs else l
dtr, dva, dte = DS(d, d.w.tolist()), DS(va), DS(te)
cm = lambda ep: {"macro_f1": f1_score(ep.label_ids, ep.predictions.argmax(-1), average="macro")}
ozet = json.load(open(R + r"\ozet.json"))
for seed in SEEDS:
    ad = f"nihai_{MOD}_norm{int(NORM)}_s{seed}"
    if ad in ozet: continue
    set_seed(seed); t0 = time.time()
    m = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3)
    args = TrainingArguments(V + r"\modeller\deney_gecici", per_device_train_batch_size=8, gradient_accumulation_steps=2, per_device_eval_batch_size=32,
                             learning_rate=3e-5, num_train_epochs=4, weight_decay=0.01, warmup_ratio=0.1, fp16=True, eval_strategy="epoch",
                             save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="macro_f1",
                             seed=seed, report_to=[], logging_steps=100, remove_unused_columns=False)
    t = T2(model=m, args=args, train_dataset=dtr, eval_dataset=dva, tokenizer=tok, compute_metrics=cm)
    t.train()
    lv = t.predict(dva).predictions; lt = t.predict(dte).predictions
    np.save(R + rf"\{ad}_dogrulama.npy", lv); np.save(R + rf"\{ad}_test_KAPALI.npy", lt)
    yv = va["label"].astype(int).values; pv = lv.argmax(-1)
    ozet[ad] = {"dogrulama_macro_f1": round(f1_score(yv, pv, average="macro"), 4), "dogrulama_ortuk_f1": round(f1_score(yv, pv, labels=[2], average="macro"), 4),
                "dogrulama_ortuk_r": round(recall_score(yv, pv, labels=[2], average="macro"), 4), "dk": round((time.time() - t0) / 60, 1)}
    json.dump(ozet, open(R + r"\ozet.json", "w", encoding="utf-8"), indent=1)
    print(ad, ozet[ad], flush=True)
    t.save_model(V + rf"\modeller\{ad}"); tok.save_pretrained(V + rf"\modeller\{ad}")
    del t, m; torch.cuda.empty_cache()

