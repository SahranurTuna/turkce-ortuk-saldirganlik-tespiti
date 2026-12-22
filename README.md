# Türkçe Yorumlarda Örtük / İroni / Pasif-Agresif Saldırganlık Tespiti

Doğal Dil İşleme dersi dönem projesi (2026). Türkçe sosyal medya yorumlarını üç sınıfa ayırır:

| Etiket | Sınıf |
|---|---|
| 0 | Normal / zararsız |
| 1 | Açık saldırgan / toksik |
| 2 | Örtük / ironi / pasif-agresif saldırgan |

Başlangıç yöntemi TF-IDF + Logistic Regression / Linear SVM; ana model ince ayarlı BERTurk
(`dbmdz/bert-base-turkish-cased`). Açıklanabilirlik için LIME, kullanım için Gradio arayüzü vardır.

## Sonuçlar (özet)

Model seçimi yalnız doğrulama kümesiyle yapıldı; test kümeleri yalnız raporlama içindir. BERTurk değerleri 3 seed ortalamasıdır.

| Model | Doğrulama (144, insan etiketi) macro F1 | Test (421) macro F1 | Test (421) örtük F1 | YouTube (142, insan etiketi) macro F1 |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0,585 | 0,570 | 0,241 | 0,441 |
| TF-IDF + Linear SVM | 0,544 | 0,572 | 0,202 | 0,436 |
| **BERTurk (nihai)** | 0,654 ± 0,029 | 0,668 ± 0,011 | 0,339 ± 0,014 | 0,505 ± 0,034 |

Tüm deneyler (kayıp fonksiyonları, eşik, kaynak dengeleme, harf tekrarı normalleştirme, XLM-R, bağlam, ek veri)
ve sınırlılıklar: [`sonuclar/tum_denemeler_ozet.md`](sonuclar/tum_denemeler_ozet.md).
Örtük sınıf zor kalmaya devam ediyor; ayrıntılar ve dürüst değerlendirme rapordadır.

## Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma

Veri klasörü (`veri/`) depoda yoktur (bkz. "Veri"). Biçim: `train.csv` (metin, label, isteğe bağlı w ağırlığı),
`validation.csv` ve `test.csv` (metin, label).

```bash
# 1) Başlangıç modelleri (TF-IDF + LR / SVM)
python src/klasik.py --veri veri

# 2) BERTurk ince ayarı (RTX 3050 4 GB'ta ~6 dk / seed)
python src/bert_egit.py --veri veri --cikti modeller/nihai_s42 --seed 42

# 3) Etiketli bir CSV'de değerlendirme (id, metin, etiket; -1 = belirsiz, dışarıda)
python src/degerlendir.py --model modeller/nihai_s42 --csv youtube_test.csv

# 4) LIME açıklaması
python src/lime_acikla.py --model modeller/nihai_s42 --metin "Ne kadar da zekisin, bu işi üç günde bitirmen büyük başarı."

# 5) Arayüz (http://127.0.0.1:7861)
python app/app.py            # model yolu: MODEL_DIR ortam değişkeni ya da modeller/nihai_s42
```

Tekrarlanabilirlik: `src/klasik.py` aynı veriyle rapordaki değerleri birebir verir. BERTurk eğitimi GPU
belirlenimsizliği nedeniyle aynı seed'de bile küçük farklar gösterebilir (seed'ler arası oynaklık örtük F1'de ±0,03–0,08).

## Veri

Kullanılan kaynaklar (ham veri depoda **yok**, kaynaklarından indirilmelidir):

- **OffensEval 2020 Türkçe** (Çöltekin, 2020) — Hugging Face `coltekin/offenseval2020_tr`, CC-BY.
- **Turkish Toxic Language** derlemesi — Hugging Face `Overfit-GM/turkish-toxic-language`, Apache-2.0
  (içinde TOLD, Jigsaw çevirisi ve siber zorbalık verisi; alt kaynakların koşulları ayrıca geçerlidir).
- **Türkçe ironi korpusu** (tr-irony; Çöltekin ve Güneş'in yanlış anlaşılan ironi korpusu olduğu düşünülüyor) — lisansı doğrulanamadı, bu yüzden paylaşılmadı.
- **YouTube yorumları** — YouTube Data API v3 ile toplanıp elle etiketlendi; kullanıcı içeriği olduğu için paylaşılmadı.

Etiketleme: eğitim etiketleri iki büyük dil modelinin (Claude ve ChatGPT, web arayüzü) aynı rehberle
(`arsiv_kod/rehber_v2.2_istem.md`) bağımsız verdiği etiketlerin uzlaşısıdır; uzlaşılamayan örnekler eğitime alınmadı
(örtük adayları hariç, 0,5 ağırlıkla). Doğrulama kümesi (144) ve YouTube testi insan etiketlidir. Test kümesinin
(421) 347 örneği iki LLM uzlaşısına, 74'ü insan kararına dayanır.

## Model ağırlıkları

Eğitilmiş model (~440 MB) GitHub dosya sınırını aştığı için depoda yoktur. Yukarıdaki 2. adımla yeniden
eğitilebilir; eğitilmiş ağırlıklar istek üzerine paylaşılabilir.

## Klasörler

| Klasör | İçerik |
|---|---|
| `src/` | Ön işleme, BERTurk eğitimi, klasik modeller, değerlendirme, LIME |
| `app/` | Gradio arayüzü |
| `sonuclar/` | Deney sonuç özetleri (metin örnekleri çıkarılmış) |
| `gorseller/` | Arayüz ekran görüntüleri |
| `arsiv_kod/` | Projenin tam iş akışı betikleri (veri hazırlama, etiket uzlaşısı, tüm deneyler). Yazarın bilgisayarındaki mutlak yolları kullanır; doğrudan çalıştırılmak için değil, yöntemin izlenebilmesi içindir. |

## Yapay zekâ kullanımı

Etiketlemede Claude ve ChatGPT kullanıldı (yukarıda). Kodun yazımında ve deneylerin yürütülmesinde
Claude (Anthropic) kodlama asistanı olarak kullanıldı. Ayrıntılar raporda.
