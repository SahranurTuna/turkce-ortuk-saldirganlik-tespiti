"""Eğitim, değerlendirme ve arayüzde kullanılan ortak ön işleme.

Kullanıcı etiketleri (@kullanici -> @USER), bağlantılar (<URL>), e-posta ve telefon numaraları maskelenir,
ironi hashtag'leri (#ironi, #sarcasm ...) silinir; emoji ve noktalama korunur.
Aşırı harf tekrarı normalleştirmesi (3+ aynı harf -> 2) denendi ama doğrulamada sonucu düşürdüğü için
nihai modelde KAPALI'dır (harf_tekrari=False).
"""
import re
import unicodedata

IRONI = re.compile(r"#\w*(ironi|irony|sarcas|sarkaz|ironik)\w*", re.I)
TEKRAR = re.compile(r"([^\W\d_])\1{2,}")
ETIKETLER = {0: "Normal", 1: "Açık saldırganlık", 2: "Örtük saldırganlık"}


def temizle(metin: str, harf_tekrari: bool = False) -> str:
    s = unicodedata.normalize("NFC", str(metin))
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<EPOSTA>", s)
    s = re.sub(r"https?://\S+|www\.\S+", "<URL>", s)
    s = re.sub(r"(?<!\w)@\w+", "@USER", s)
    s = re.sub(r"(?<!\d)(\+?90[\s-]?)?0?\(?[2-5]\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)", "<TELEFON>", s)
    s = re.sub(r"[ \t]+", " ", IRONI.sub(" ", s)).strip()
    return TEKRAR.sub(r"\1\1", s) if harf_tekrari else s
