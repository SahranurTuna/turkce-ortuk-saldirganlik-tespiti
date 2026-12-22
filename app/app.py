# Nihai modelle calisan Gradio arayuzu.
# Model yolu: MODEL_DIR ortam degiskeni ya da varsayilan modeller/nihai_s42.
import os, re, unicodedata
from pathlib import Path
import torch, gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = os.environ.get("MODEL_DIR", str(Path(__file__).resolve().parent.parent / "modeller" / "nihai_s42"))
ETIKET = {0: "Normal", 1: "Açık saldırganlık", 2: "Örtük saldırganlık"}
IRONI = re.compile(r"#\w*(ironi|irony|sarcas|sarkaz|ironik)\w*", re.I)

def onisle(s):
    # Egitim verisiyle ayni on isleme: e-posta, URL, kullanici adi ve telefon maskelenir, ironi hashtag'i silinir; emoji ve noktalama korunur.
    s = unicodedata.normalize("NFC", str(s))
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<EPOSTA>", s); s = re.sub(r"https?://\S+|www\.\S+", "<URL>", s)
    s = re.sub(r"(?<!\w)@\w+", "@USER", s)
    s = re.sub(r"(?<!\d)(\+?90[\s-]?)?0?\(?[2-5]\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)", "<TELEFON>", s)
    return re.sub(r"[ \t]+", " ", IRONI.sub(" ", s)).strip()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True).to(dev).eval()

def tahmin(yorum):
    if not isinstance(yorum, str) or not yorum.strip():
        raise gr.Error("Lütfen bir yorum giriniz.")
    m = onisle(yorum)
    e = tok(m, return_tensors="pt", truncation=True, max_length=256).to(dev)
    with torch.inference_mode():
        p = torch.softmax(model(**e).logits.float(), -1)[0].cpu().tolist()
    k = max(range(3), key=lambda i: p[i])
    return ETIKET[k], {ETIKET[i]: p[i] for i in range(3)}, m

demo = gr.Interface(
    fn=tahmin,
    inputs=gr.Textbox(label="Analiz edilecek yorum", placeholder="Türkçe bir yorum giriniz...", lines=4),
    outputs=[gr.Textbox(label="Tahmin edilen sınıf"), gr.Label(label="Sınıf skorları", num_top_classes=3), gr.Textbox(label="Ön işleme sonrası metin")],
    title="Türkçe Örtük Saldırganlık Analizi (nihai BERTurk)",
    description="Nihai model: bağlamsız BERTurk (dbmdz/bert-base-turkish-cased), seed 42. Test (421): macro F1 0,653, örtük F1 0,325. "
                "Skorlar kalibre edilmiş olasılık değildir; tahminler kesin karar niteliği taşımaz.",
    flagging_mode="never", submit_btn="Yorumu Analiz Et", clear_btn="Temizle")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7861)), share=False, show_error=True)

