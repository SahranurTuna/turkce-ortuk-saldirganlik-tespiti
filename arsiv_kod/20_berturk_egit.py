# Asama 1 BERTurk egitimi. Model secimi yalniz dogrulama (insan etiketli) uzerinden; test yalniz son degerlendirme.
# Kullanim: egitim_env\Scripts\python kod\20_berturk_egit.py 42 7 2026
import sys, os, json, time
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, set_seed
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix, accuracy_score
sys.stdout.reconfigure(encoding="utf-8")
V = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2"; D = V + r"\veri\asama1"; R = V + r"\sonuclar\asama1"
MODEL = "dbmdz/bert-base-turkish-cased"; MAXLEN = 256
os.makedirs(R, exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL)
oku = lambda a: pd.read_csv(D + rf"\{a}.csv", dtype=str, keep_default_na=False)
tr, va, te = oku("train"), oku("validation"), oku("test")
class DS(Dataset):
    def __init__(s, d): s.e = tok(list(d["metin"]), truncation=True, max_length=MAXLEN); s.y = d["label"].astype(int).tolist()
    def __len__(s): return len(s.y)
    def __getitem__(s, i): return {**{k: torch.tensor(v[i]) for k, v in s.e.items()}, "labels": torch.tensor(s.y[i])}
def metr(y, p):
    pr, rc, f, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0),
            **{f"{n}_{m}": float(v[i]) for i, n in enumerate(["normal", "acik", "ortuk"]) for m, v in (("p", pr), ("r", rc), ("f1", f))},
            "karisiklik": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}
cm = lambda ep: {"macro_f1": f1_score(ep.label_ids, ep.predictions.argmax(-1), average="macro")}
dtr, dva, dte = DS(tr), DS(va), DS(te)
sonuc = {}
for seed in [int(s) for s in sys.argv[1:]] or [42]:
    set_seed(seed); t0 = time.time(); out = V + rf"\modeller\asama1_seed{seed}"
    m = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3)
    args = TrainingArguments(out, per_device_train_batch_size=8, gradient_accumulation_steps=2, per_device_eval_batch_size=32,
                             learning_rate=2e-5, num_train_epochs=4, weight_decay=0.01, warmup_ratio=0.1, fp16=True,
                             eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
                             metric_for_best_model="macro_f1", seed=seed, report_to=[], logging_steps=50)
    t = Trainer(model=m, args=args, train_dataset=dtr, eval_dataset=dva, tokenizer=tok, compute_metrics=cm)
    t.train()
    pv = t.predict(dva).predictions.argmax(-1); pt = t.predict(dte).predictions.argmax(-1)
    yv = va["label"].astype(int).values; yt = te["label"].astype(int).values
    zi = ((va["label"] == "0") & (va["ironi"] == "var")).values
    r = {"dogrulama": metr(yv, pv), "dogrulama_zararsiz_ironi_ortuk_orani": float((pv[zi] == 2).mean()), "zararsiz_ironi_n": int(zi.sum()),
         "test": metr(yt, pt), "sure_dk": round((time.time() - t0) / 60, 1)}
    for k in ("iki_LLM_uzlasisi", "insan_karari"):
        mk = (te["etiket_kaynagi"] == k).values; r[f"test_{k}"] = metr(yt[mk], pt[mk])
    sonuc[seed] = r
    pd.DataFrame({"id": te["id"], "gercek": yt, "tahmin": pt}).to_csv(R + rf"\test_tahmin_seed{seed}.csv", index=False)
    t.save_model(out + r"\en_iyi"); json.dump(sonuc, open(R + r"\sonuclar.json", "w", encoding="utf-8"), indent=1)
    print(seed, "dogrulama F1", round(r["dogrulama"]["macro_f1"], 3), "test F1", round(r["test"]["macro_f1"], 3), "ortuk F1", round(r["test"]["ortuk_f1"], 3), r["sure_dk"], "dk", flush=True)
