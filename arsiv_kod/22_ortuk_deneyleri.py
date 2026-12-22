# Ortuk sinifini guclendirme deneyleri (fine-tuning varyantlari). Secim YALNIZ dogrulama (144 insan) ile; teste bakilmaz.
# Her kosu dogrulama logitlerini kaydeder; test logitleri ayri dosyada saklanir ama bu betik onlari degerlendirmez.
import sys, os, json, time, itertools
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, set_seed
from sklearn.metrics import f1_score
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; D = V + r"\veri\asama1"; R = V + r"\sonuclar\asama1_deney"; os.makedirs(R, exist_ok=True)
MODEL = "dbmdz/bert-base-turkish-cased"; MAXLEN = 256
tok = AutoTokenizer.from_pretrained(MODEL)
oku = lambda a: pd.read_csv(D + rf"\{a}.csv", dtype=str, keep_default_na=False)
tr, va, te = oku("train"), oku("validation"), oku("test")
class DS(Dataset):
    def __init__(s, d): s.e = tok(list(d["metin"]), truncation=True, max_length=MAXLEN); s.y = d["label"].astype(int).tolist()
    def __len__(s): return len(s.y)
    def __getitem__(s, i): return {**{k: torch.tensor(v[i]) for k, v in s.e.items()}, "labels": torch.tensor(s.y[i])}
dtr, dva, dte = DS(tr), DS(va), DS(te)
say = np.bincount(tr["label"].astype(int), minlength=3)
AG = {"ce": None, "agirlikli": torch.tensor(np.sqrt(say.max() / say), dtype=torch.float), "focal": None}
class T2(Trainer):
    kayip = "ce"
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        y = inputs.pop("labels"); out = model(**inputs); lg = out.logits.float()
        if self.kayip == "focal":
            lp = torch.log_softmax(lg, -1).gather(1, y[:, None]).squeeze(1); l = (-(1 - lp.exp()) ** 2 * lp).mean()
        else:
            w = AG[self.kayip]; l = torch.nn.functional.cross_entropy(lg, y, weight=None if w is None else w.to(lg.device))
        return (l, out) if return_outputs else l
cm = lambda ep: {"macro_f1": f1_score(ep.label_ids, ep.predictions.argmax(-1), average="macro")}
ozet = json.load(open(R + r"\ozet.json")) if os.path.exists(R + r"\ozet.json") else {}
for kayip, lr, seed in itertools.product(["agirlikli", "focal", "ce"], [2e-5, 3e-5], [42, 7]):
    ad = f"{kayip}_lr{lr:.0e}_s{seed}"
    if ad in ozet: continue
    set_seed(seed); t0 = time.time()
    m = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3)
    args = TrainingArguments(V + r"\modeller\deney_gecici", per_device_train_batch_size=8, gradient_accumulation_steps=2, per_device_eval_batch_size=32,
                             learning_rate=lr, num_train_epochs=4, weight_decay=0.01, warmup_ratio=0.1, fp16=True, eval_strategy="epoch",
                             save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="macro_f1",
                             seed=seed, report_to=[], logging_steps=100)
    t = T2(model=m, args=args, train_dataset=dtr, eval_dataset=dva, tokenizer=tok, compute_metrics=cm); t.kayip = kayip
    t.train()
    lv = t.predict(dva).predictions; lt = t.predict(dte).predictions
    np.save(R + rf"\{ad}_dogrulama.npy", lv); np.save(R + rf"\{ad}_test_KAPALI.npy", lt)
    yv = va["label"].astype(int).values; pv = lv.argmax(-1)
    ozet[ad] = {"dogrulama_macro_f1": round(f1_score(yv, pv, average="macro"), 4),
                "dogrulama_ortuk_f1": round(f1_score(yv, pv, labels=[2], average="macro"), 4), "dk": round((time.time() - t0) / 60, 1)}
    json.dump(ozet, open(R + r"\ozet.json", "w", encoding="utf-8"), indent=1)
    print(ad, ozet[ad], flush=True)
    del t, m; torch.cuda.empty_cache()
