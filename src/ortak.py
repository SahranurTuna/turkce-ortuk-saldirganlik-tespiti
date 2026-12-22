"""Betiklerin ortak kullandığı veri kontrolleri, ölçümler ve model bilgisi (metadata) işlevleri."""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from onisleme import ETIKETLER, temizle

SINIFLAR = [0, 1, 2]
MAX_LEN = 256
BILGI_DOSYASI = "model_bilgisi.json"


class VeriHatasi(ValueError):
    """Girdi dosyası beklenen biçimde olmadığında verilen, kullanıcıya gösterilecek hata."""


def _satirlar(maske):
    no = [int(i) + 1 for i in np.flatnonzero(np.asarray(maske))]
    return f"{len(no)} kayıt (kayıt no: {', '.join(map(str, no[:5]))}{' ...' if len(no) > 5 else ''})"


def _oku(yol, zorunlu):
    if not os.path.isfile(yol):
        raise VeriHatasi(f"Dosya bulunamadı: {yol}")
    d = pd.read_csv(yol, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d.columns = [str(c).strip().lower() for c in d.columns]
    if "metin" not in d and "text" in d:
        d = d.rename(columns={"text": "metin"})
    a, b = zorunlu[1], {"label": "etiket", "etiket": "label"}[zorunlu[1]]
    if a not in d and b in d:
        d = d.rename(columns={b: a})
    eksik = [c for c in zorunlu if c not in d]
    if eksik:
        raise VeriHatasi(f"{yol}: gerekli sütun eksik: {', '.join(eksik)}. Bulunan sütunlar: {', '.join(d.columns)}")
    d[a] = d[a].str.strip()
    return d


def _dogrula(d, yol, etiket, izinli):
    bos = d["metin"].str.strip() == ""
    if bos.any():
        raise VeriHatasi(f"{yol}: boş metin var: {_satirlar(bos)}")
    gecersiz = ~d[etiket].isin(izinli)
    if gecersiz.any():
        raise VeriHatasi(f"{yol}: geçersiz etiket var: {_satirlar(gecersiz)}. İzin verilen değerler: {', '.join(izinli)}")


def oku_egitim(klasor, ad):
    """train / validation / test.csv dosyasını okur; yalnız 0, 1, 2 etiketlerini kabul eder."""
    yol = os.path.join(klasor, f"{ad}.csv")
    d = _oku(yol, ["metin", "label"])
    if d.empty:
        raise VeriHatasi(f"{yol}: geçerli örnek yok.")
    _dogrula(d, yol, "label", ["0", "1", "2"])
    eksik = {"0", "1", "2"} - set(d["label"])
    if ad == "train" and eksik:
        raise VeriHatasi(f"{yol}: eğitimde örneği olmayan sınıf: {', '.join(sorted(eksik))}")
    if ad == "train":
        if "w" in d:
            w = pd.to_numeric(d["w"], errors="coerce").astype(float)
            kotu = ~(np.isfinite(w) & (w > 0))
            if kotu.any():
                raise VeriHatasi(f"{yol}: 'w' ağırlıkları sonlu ve pozitif olmalı: {_satirlar(kotu)}")
            d["w"] = w
        else:
            d["w"] = 1.0
    islenmemis = int((d["metin"].map(temizle) != d["metin"].str.strip()).sum())
    if islenmemis:
        print(f"UYARI: {yol}: {islenmemis} metin ön işlemeden geçmemiş görünüyor (src/onisleme.py, temizle).")
    return d


def oku_degerlendirme(yol):
    """Etiketli değerlendirme CSV'si; -1 (belirsiz) kayıtlar çıkarılır. (veri, çıkarılan sayısı) döndürür."""
    d = _oku(yol, ["metin", "etiket"])
    _dogrula(d, yol, "etiket", ["0", "1", "2", "-1"])
    g = d[d["etiket"] != "-1"].copy()
    if g.empty:
        raise VeriHatasi(f"{yol}: belirsiz (-1) kayıtlar çıkarılınca geçerli örnek kalmadı.")
    return g, len(d) - len(g)


def _anahtar(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()


def cakisma_kontrol(kumeler, esik=0.80):
    """Kümeler arasında aynı metin varsa hata verir; yakın tekrarları (karakter TF-IDF kosinüs >= eşik) sayar."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    m = {ad: d["metin"].map(_anahtar) for ad, d in kumeler.items()}
    adlar = list(m)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat(list(m.values())))
    X = {ad: vec.transform(s) for ad, s in m.items()}
    yakin = {}
    for i, a in enumerate(adlar):
        for b in adlar[i + 1:]:
            ayni = len(set(m[a]) & set(m[b]))
            if ayni:
                raise VeriHatasi(f"Veri sızıntısı: {a} ve {b} kümelerinde {ayni} ortak metin var.")
            yakin[f"{a}-{b}"] = int((cosine_similarity(X[b], X[a]).max(1) >= esik).sum())
    if any(yakin.values()):
        print(f"UYARI: kümeler arasında yakın tekrar var (kosinüs >= {esik}): {yakin}")
    return yakin


def macro_f1(y, p):
    return float(f1_score(y, p, labels=SINIFLAR, average="macro", zero_division=0))


def olc(y, p):
    """Üç sınıf sabit tutularak hesaplanan ölçümler; toplamlar örnek sayısıyla karşılaştırılır."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=int)
    if len(y) == 0 or len(y) != len(p):
        raise VeriHatasi(f"Etiket ve tahmin sayısı uyumsuz ya da boş: {len(y)} / {len(p)}")
    pr, rc, f, destek = precision_recall_fscore_support(y, p, labels=SINIFLAR, zero_division=0)
    cm = confusion_matrix(y, p, labels=SINIFLAR)
    if cm.sum() != len(y) or destek.sum() != len(y):
        raise VeriHatasi("Karışıklık matrisi ya da destek toplamı örnek sayısıyla uyuşmuyor (0, 1, 2 dışında değer olabilir).")
    return {"n": int(len(y)), "macro_f1": macro_f1(y, p),
            "sinif": {ad: {"P": float(pr[i]), "R": float(rc[i]), "F1": float(f[i]), "destek": int(destek[i])}
                      for i, ad in enumerate(["Normal", "Acik", "Ortuk"])},
            "karisiklik": cm.tolist()}


def bilgi_yaz(klasor, bilgi):
    with open(os.path.join(klasor, BILGI_DOSYASI), "w", encoding="utf-8") as f:
        json.dump(bilgi, f, ensure_ascii=False, indent=1)


def bilgi_oku(klasor):
    """Model klasöründeki yapılandırmayı okur. Dosya yoksa nihai modelin ayarları kullanılır, sonuç bilgisi boş kalır."""
    b = {"max_len": MAX_LEN, "harf_tekrari": False, "etiketler": {str(k): v for k, v in ETIKETLER.items()}}
    yol = os.path.join(klasor, BILGI_DOSYASI)
    if os.path.isfile(yol):
        with open(yol, encoding="utf-8") as f:
            b.update(json.load(f))
    if b["etiketler"] != {str(k): v for k, v in ETIKETLER.items()}:
        raise VeriHatasi(f"{yol}: etiket eşlemesi koddakiyle uyuşmuyor.")
    return b


def model_kontrol(klasor):
    """Model klasöründe gerekli dosyalar yoksa anlaşılır hata verir."""
    var = lambda *a: any(os.path.isfile(os.path.join(klasor, x)) for x in a)
    eksik = [ad for ad, ok in (("config.json", var("config.json")),
                               ("model.safetensors", var("model.safetensors", "pytorch_model.bin")),
                               ("tokenizer.json veya vocab.txt", var("tokenizer.json", "vocab.txt"))) if not ok]
    if eksik:
        raise VeriHatasi(f"Model dosyaları bulunamadı.\n  Klasör: {klasor}\n  Eksik: {', '.join(eksik)}\n"
                         "  Model ağırlıkları depoda yer almaz. README'deki eğitim adımıyla modeli oluşturun ya da\n"
                         "  MODEL_DIR ortam değişkenini (betiklerde --model) model klasörüne yönlendirin.")
