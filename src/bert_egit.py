"""BERTurk ince ayarı (nihai modelin ayarları).

Girdi klasörü (--veri) şu dosyaları içermelidir (UTF-8 CSV):
  train.csv       metin, label (0/1/2), isteğe bağlı w (örnek ağırlığı; yoksa 1)
  validation.csv  metin, label   -> model seçimi (en iyi epok) YALNIZ bununla
  test.csv        metin, label   -> yalnız son raporlama
Nihai modelde train.csv = iki LLM uzlaşısıyla etiketlenmiş 3.392 örnek (w=1) + uzlaşılamayan ama en az bir
etiketleyicinin örtük dediği 296 örnek (label=2, w=0.5).

Örnek: python src/bert_egit.py --veri veri --cikti modeller/nihai_s42 --seed 42
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, set_seed
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

ap = argparse.ArgumentParser()
ap.add_argument("--veri", required=True); ap.add_argument("--cikti", required=True); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--model", default="dbmdz/bert-base-turkish-cased"); ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--epok", type=int, default=4); ap.add_argument("--max_len", type=int, default=256)
A = ap.parse_args()
oku = lambda a: pd.read_csv(os.path.join(A.veri, f"{a}.csv"), dtype=str, keep_default_na=False)
tr, va, te = oku("train"), oku("validation"), oku("test")
tr["w"] = tr["w"].astype(float) if "w" in tr else 1.0
tok = AutoTokenizer.from_pretrained(A.model)


class DS(Dataset):
    def __init__(s, d, w=None):
        s.e = tok(list(d["metin"]), truncation=True, max_length=A.max_len); s.y = d["label"].astype(int).tolist(); s.w = w
    def __len__(s): return len(s.y)
    def __getitem__(s, i):
        x = {**{k: torch.tensor(v[i]) for k, v in s.e.items()}, "labels": torch.tensor(s.y[i])}
        if s.w is not None: x["w"] = torch.tensor(s.w[i], dtype=torch.float)
        return x


class AgirlikliTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        y = inputs.pop("labels"); w = inputs.pop("w", None); out = model(**inputs)
        l = torch.nn.functional.cross_entropy(out.logits.float(), y, reduction="none")
        l = (l * w).sum() / w.sum() if w is not None else l.mean()
        return (l, out) if return_outputs else l


def olc(y, p):
    pr, rc, f, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"macro_f1": f1_score(y, p, average="macro"), **{f"{n}_{q}": float(v[i]) for i, n in enumerate(["normal", "acik", "ortuk"])
            for q, v in (("p", pr), ("r", rc), ("f1", f))}, "karisiklik": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}


set_seed(A.seed); t0 = time.time()
model = AutoModelForSequenceClassification.from_pretrained(A.model, num_labels=3)
args = TrainingArguments(A.cikti + "_ckpt", per_device_train_batch_size=8, gradient_accumulation_steps=2, per_device_eval_batch_size=32,
                         learning_rate=A.lr, num_train_epochs=A.epok, weight_decay=0.01, warmup_ratio=0.1, fp16=torch.cuda.is_available(),
                         eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
                         metric_for_best_model="macro_f1", seed=A.seed, report_to=[], logging_steps=100, remove_unused_columns=False)
t = AgirlikliTrainer(model=model, args=args, train_dataset=DS(tr, tr["w"].tolist()), eval_dataset=DS(va), tokenizer=tok,
                     compute_metrics=lambda ep: {"macro_f1": f1_score(ep.label_ids, ep.predictions.argmax(-1), average="macro")})
t.train()
sonuc = {"seed": A.seed, "dogrulama": olc(va.label.astype(int), t.predict(DS(va)).predictions.argmax(-1)),
         "test": olc(te.label.astype(int), t.predict(DS(te)).predictions.argmax(-1)), "dakika": round((time.time() - t0) / 60, 1)}
t.save_model(A.cikti); tok.save_pretrained(A.cikti)
json.dump(sonuc, open(os.path.join(A.cikti, "sonuc.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps({k: (v["macro_f1"], v["ortuk_f1"]) for k, v in sonuc.items() if isinstance(v, dict)}))
