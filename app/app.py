"""Nihai modelle çalışan Gradio arayüzü.

Model yolu: MODEL_DIR ortam değişkeni ya da varsayılan modeller/nihai_s42.
"""
import os
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "src"))
from onisleme import ETIKETLER, temizle
from ortak import VeriHatasi, bilgi_oku, model_kontrol

MODEL_DIR = os.environ.get("MODEL_DIR", str(KOK / "modeller" / "nihai_s42"))
try:
    model_kontrol(MODEL_DIR)
    BILGI = bilgi_oku(MODEL_DIR)
except VeriHatasi as h:
    sys.exit(f"HATA: {h}")

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True).to(dev).eval()


def aciklama(b):
    """Skorlar yalnız model klasöründeki bilgi dosyasında varsa gösterilir."""
    s = ""
    if b.get("temel_model") and "seed" in b:
        s = f"Model: bağlamsız BERTurk ({b['temel_model']}), seed {b['seed']}. "
    t = b.get("sonuclar", {}).get("test")
    if t:
        macro, ortuk = (f"{t[k]:.3f}".replace(".", ",") for k in ("macro_f1", "ortuk_f1"))
        s += f"Test ({t['n']}): macro F1 {macro}, örtük F1 {ortuk}. "
    return s + "Skorlar kalibre edilmiş olasılık değildir; tahminler kesin karar niteliği taşımaz."


def tahmin(yorum):
    if not isinstance(yorum, str) or not yorum.strip():
        raise gr.Error("Lütfen bir yorum giriniz.")
    m = temizle(yorum, BILGI["harf_tekrari"])
    if not m:
        raise gr.Error("Ön işlemeden sonra yorumda analiz edilecek metin kalmadı. Lütfen metin içeren bir yorum giriniz.")
    e = tok(m, return_tensors="pt", truncation=True, max_length=BILGI["max_len"]).to(dev)
    with torch.inference_mode():
        p = torch.softmax(model(**e).logits.float(), -1)[0].cpu().tolist()
    k = max(range(3), key=lambda i: p[i])
    return ETIKETLER[k], {ETIKETLER[i]: p[i] for i in range(3)}, m


demo = gr.Interface(
    fn=tahmin,
    inputs=gr.Textbox(label="Analiz edilecek yorum", placeholder="Türkçe bir yorum giriniz...", lines=4),
    outputs=[gr.Textbox(label="Tahmin edilen sınıf"), gr.Label(label="Sınıf skorları", num_top_classes=3), gr.Textbox(label="Ön işleme sonrası metin")],
    title="Türkçe Örtük Saldırganlık Analizi (nihai BERTurk)",
    description=aciklama(BILGI),
    flagging_mode="never", submit_btn="Yorumu Analiz Et", clear_btn="Temizle")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7861)), share=False, show_error=True)
