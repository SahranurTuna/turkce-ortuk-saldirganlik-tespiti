# Asama 2 (27): veri\asama2 train (asama1 + 1.222 yeni uzlasi) + iki asamanin ayrisan ortuk adaylari W agirlikla (W=0: eklenmez).
# Adim 2: ayrisan orneklerden en az bir etiketleyicinin 2 dedigi orneklerin ortuk (2) olarak, dusuk ornek agirligiyla egitime eklenmesi.
# Kullanim: python kod\23_ayrisan_ortuk_ekle.py 0.5 42 7   (agirlik, seedler). Secim yalniz dogrulama.
import sys, os, json, time, re
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, set_seed
from sklearn.metrics import f1_score, recall_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; D = V + r"\veri\asama1"; R = V + r"\sonuclar\asama1_deney"
W = float(sys.argv[1]); SEEDS = [int(s) for s in sys.argv[2:]]
MODEL = "dbmdz/bert-base-turkish-cased"; tok = AutoTokenizer.from_pretrained(MODEL)
oku = lambda a: pd.read_csv(D + rf"\{a}.csv", dtype=str, keep_default_na=False)
va, te = oku("validation"), oku("test"); tr = pd.read_csv(V + r"\veri\asama2\train.csv", dtype=str, keep_default_na=False)
a = pd.read_csv(V + r"\toplu\islenmis\asama1_ayrisan.csv", dtype=str, keep_default_na=False)
a = a[(a.claude == "2") | (a.ikinci == "2")][["metin"]]; a = pd.concat([a, pd.read_csv(V + r"\veri\asama2\ayrisan_ortuk_aday_asama2.csv", dtype=str, keep_default_na=False)[["metin"]]], ignore_index=True)
norm = lambda s: re.sub(r"\s+", " ", str(s).lower()).strip()
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([a.metin, va.metin, te.metin, tr.metin]).map(norm))
A = vec.transform(a.metin.map(norm))
yak = np.maximum(cosine_similarity(A, vec.transform(va.metin.map(norm))).max(1), cosine_similarity(A, vec.transform(te.metin.map(norm))).max(1))
a = a[(yak < 0.80) & ~a.metin.isin(tr.metin)]
ek = pd.DataFrame({"metin": a.metin, "label": "2", "w": W})
if W == 0: ek = ek.iloc[:0]
d = pd.concat([tr.assign(w=1.0)[["metin", "label", "w"]], ek], ignore_index=True)
print("eklenen ortuk aday", len(ek), "toplam", len(d), flush=True)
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
dtr, dva, dte = DS(d, d["w"].astype(float).tolist()), DS(va), DS(te)
cm = lambda ep: {"macro_f1": f1_score(ep.label_ids, ep.predictions.argmax(-1), average="macro")}
ozet = json.load(open(R + r"\ozet.json"))
for seed in SEEDS:
    ad = f"asama2_ayrisan{W}_ce_lr3e-05_s{seed}"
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
                "dogrulama_ortuk_r": round(recall_score(yv, pv, labels=[2], average="macro"), 4), "eklenen": len(ek), "dk": round((time.time() - t0) / 60, 1)}
    json.dump(ozet, open(R + r"\ozet.json", "w", encoding="utf-8"), indent=1)
    print(ad, ozet[ad], flush=True)
    del t, m; torch.cuda.empty_cache()

