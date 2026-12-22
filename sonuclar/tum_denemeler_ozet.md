# Türkçe Örtük Saldırganlık: Tüm Denemelerin Sayısal Özeti (v2, 21 Aralık 2026)

Sınıflar: 0 Normal, 1 Açık, 2 Örtük. Tüm sayılar proje dosyalarından hesaplandı (kod\28_ozet_tablo.py, kod\19, 26 kontrol dosyaları).

## 1. Etiketleyici seçimi (pilot, 400 örnek; 150'si insan etiketli, kalibrasyonlu)

| Etiketleyici | İnsan etiketiyle uyum, kalibrasyon öncesi | İnsan etiketiyle uyum, kalibrasyon sonrası |
|---|---|---|
| Claude | %66 | %79 |
| ChatGPT | %64 | %78 |
| Gemma2 (yerel) | %40 | %49 |

**Kalibrasyon sonrası değerler bağımsız doğruluk değildir.** İki LLM'in de örtük, insanın normal dediği 17 örnek yeniden incelendi ve 16'sında insan kararı örtük olarak değiştirildi. Yalnız bu yöndeki ayrışmalar incelendiği için uyum LLM'ler lehine yükselmiştir. Doğrulama kümesi (144) de bu düzeltilmiş insan etiketlerini kullanır.

Claude+ChatGPT uzlaşısının kabul edilen örneklerde insan etiketinden ayrışma oranı kalibrasyon öncesi ≈ %30, sonrası ≈ %13 (normal %5, açık %25, örtük %20); Claude+Gemma2 öncesi ≈ %37, sonrası ≈ %19. Seçilen çift: Claude + ChatGPT.

## 2. Veri aşamaları

| Aşama | Kaynak | Örnek | Uzlaşı kabul | Kabul dağılımı (0 / 1 / 2) | Ayrışan | Belirsiz |
|---|---|---|---|---|---|---|
| A1 mevcut | eski 1.983 (ironi, OffensEval, TOLD, Jigsaw, zorbalık) | 1.983 | 1.787 | | 194 | 2 |
| A1 yeni | ironi 587, OffensEval 700, TOLD 310 | 1.597 | 1.366 | | 213 | 18 |
| A1 toplam | | 3.580 | 3.153 (%88) | 2.155 / 703 / 295 | 407 | 20 |
| A2 | OffensEval (1.208 saldırgan, 292 değil işaretli) | 1.500 | 1.222 (%81) | 592 / 359 / 271 | 278 (−1 dahil) | |

- Claude sınıfına göre kabul oranı: A1 → normal %90, açık %92, örtük %70; A2 → normal %87, açık %91, örtük %64.
- Kümeler (sızıntı kontrolü: char 3–5 TF-IDF kosinüs ≥ 0,80 elendi):
  - Eğitim A1: 3.392 (2.294 / 763 / 335). Eğitim A2: 4.614 (2.886 / 1.122 / 606).
  - Ayrışan örtük adayları (en az bir etiketleyici 2 dedi): A1 296, A2 ile birlikte 515.
  - Doğrulama: 144 pilot örneği, insan etiketli (78 / 34 / 32). Model seçimi yalnız bu kümeyle.
  - Test 421 (dondurulmuş, 284 / 81 / 56): 347'si iki LLM uzlaşısı, 74'ü insan kararı.
  - Test v2.2: aynı 421 örnek v2.2 rehberiyle Claude+ChatGPT tarafından yeniden etiketlendi; 363'ünde uzlaşı (251 / 69 / 43). Uzlaşılan örneklerde eski test etiketiyle uyum %93,9.

## 3. Model deneyleri

XLM-R satırı dışında hepsi BERTurk (dbmdz/bert-base-turkish-cased), max_len 256, 4 epok, batch 16, fp16, bağlamsız. Değerler seed'ler arası ortalama ± popülasyon standart sapmasıdır (ddof=0).

Seçim kuralı: yapılandırmalar yalnız doğrulama kümesinde, ortak seed'ler üzerinde karşılaştırıldı; önce macro F1'e, eşitlikte örtük F1'e bakıldı. CE (lr 3e-5) ile 0,5 ağırlıklı aday yaklaşımı ortak iki seed'de (42 ve 7) aynı doğrulama macro F1'ini verdi (üç ondalıkla 0,659; dört ondalıkla 0,6591 ve 0,6589). Örtük F1'i daha yüksek olan (0,575; CE'de 0,517) ağırlıklı yaklaşım seçildi. Tablodaki 0.654, bu ayarın üçüncü seed'i (2026) de içeren ortalamasıdır; CE lr 3e-5 üçüncü seed'le çalıştırılmadı.

Test sonuçları seçim ölçütü olarak kullanılmadı. Ancak önceki aşamaların test sonuçları görüldükten sonra yeni deneyler planlandı; bu sonuçlar deney planlamasını dolaylı olarak etkilemiş olabilir.

| Model                                      |   Seed | Doğr. macro F1   | Doğr. örtük F1   | Test421 macro F1   | Test421 örtük F1   | Test v2.2 macro F1   | Test v2.2 örtük F1   |
|:-------------------------------------------|-------:|:-----------------|:-----------------|:-------------------|:-------------------|:---------------------|:---------------------|
| A1 ilk BERTurk (CE, lr 2e-5)               |      3 | 0.634 ± 0.012    | 0.484 ± 0.031    | 0.640 ± 0.016      | 0.258 ± 0.036      | 0.715 ± 0.014        | 0.395 ± 0.033        |
| A1 CE lr 2e-5 (deney tekrarı)              |      2 | 0.638 ± 0.042    | 0.468 ± 0.042    | 0.634 ± 0.027      | 0.222 ± 0.070      | 0.698 ± 0.030        | 0.338 ± 0.081        |
| A1 CE lr 3e-5                              |      2 | 0.659 ± 0.005    | 0.517 ± 0.000    | 0.627 ± 0.016      | 0.263 ± 0.037      | 0.700 ± 0.002        | 0.387 ± 0.007        |
| A1 sınıf ağırlıklı lr 2e-5                 |      2 | 0.644 ± 0.001    | 0.519 ± 0.004    | 0.641 ± 0.027      | 0.305 ± 0.066      | 0.695 ± 0.023        | 0.389 ± 0.066        |
| A1 sınıf ağırlıklı lr 3e-5                 |      2 | 0.641 ± 0.010    | 0.504 ± 0.012    | 0.654 ± 0.016      | 0.323 ± 0.071      | 0.721 ± 0.004        | 0.439 ± 0.014        |
| A1 focal lr 2e-5                           |      2 | 0.622 ± 0.041    | 0.470 ± 0.063    | 0.644 ± 0.003      | 0.279 ± 0.006      | 0.708 ± 0.010        | 0.392 ± 0.036        |
| A1 focal lr 3e-5                           |      2 | 0.628 ± 0.014    | 0.458 ± 0.050    | 0.618 ± 0.025      | 0.241 ± 0.055      | 0.688 ± 0.030        | 0.369 ± 0.053        |
| A1 + ayrışan örtük adayı (w 0.3)           |      2 | 0.623 ± 0.000    | 0.489 ± 0.020    | 0.660 ± 0.007      | 0.335 ± 0.011      | 0.696 ± 0.008        | 0.376 ± 0.015        |
| A1 + ayrışan örtük adayı (w 0.5) [SEÇİLEN] |      3 | 0.654 ± 0.007    | 0.553 ± 0.035    | 0.647 ± 0.009      | 0.311 ± 0.025      | 0.703 ± 0.005        | 0.392 ± 0.013        |
| A2 (+1.222 OffensEval)                     |      3 | 0.626 ± 0.021    | 0.478 ± 0.082    | 0.651 ± 0.031      | 0.277 ± 0.084      | 0.721 ± 0.029        | 0.394 ± 0.071        |
| A2 + ayrışan örtük adayı (w 0.5)           |      3 | 0.627 ± 0.019    | 0.522 ± 0.028    | 0.647 ± 0.007      | 0.345 ± 0.042      | 0.704 ± 0.017        | 0.412 ± 0.006        |
| XLM-R large (A1 verisi, Colab)              |      3 | 0.611 ± 0.029    | 0.444 ± 0.079    | 0.640 ± 0.013      | 0.260 ± 0.032      | 0.702 ± 0.008        | 0.363 ± 0.015        |
| Eski nihai model (v1)                      |      1 | –                | –                | 0.659              | 0.383              | 0.702                | 0.436                |

Ek denemeler (tabloda ayrı satır değil):
- Örtük karar eşiği kaydırma (örtük logitine +0,5…+2): doğrulamada örtük duyarlılığı arttı (ör. CE lr 3e-5: 0,47 → 0,64) ama macro F1 düştü (0,659 → 0,626); kullanılmadı.
- XLM-R large (xlm-roberta-large, Colab, A1 eğitim verisi, 3 seed; sonuclar\xlmr\): BERTurk ilk eğitimle aynı veriyle. Doğrulamada BERTurk'ün gerisinde (macro 0,611 vs 0,634; örtük 0,444 vs 0,484), testte eşit (0,640 / örtük 0,260). İlk 2–3 epokta hiç örtük tahmin etmedi, en iyi epok 6: az eğitilmiş olabilir.
- Aynı ayarla tekrarlanan koşular (A1 ilk BERTurk ile "deney tekrarı") GPU belirlenimsizliği nedeniyle farklı sonuç verdi; seed oynaklığı ±0,03–0,08 örtük F1 düzeyinde.

## 4. Seçilen model: A1 + ayrışan örtük adayı (w 0.5), 3 seed ortalaması

Bu bölüm seçim aşamasındaki ilk koşulara aittir. Aynı ayarın yeniden eğitilip kaydedilen nihai modelinin değerleri 7. bölümdedir.

Zararsız ironiyi örtük tahmin etme oranı (doğrulama): 1/7 (her seed). Test alt kümeleri macro F1: LLM uzlaşısı 347 → 0,703; insan kararı 74 → 0,383.

Sınıf bazında ölçütler ve ortalama karışıklık matrisleri (3 seed ortalaması):

### Doğrulama (144)

|        |   Kesinlik |   Duyarlılık |    F1 |
|:-------|-----------:|-------------:|------:|
| Normal |      0.776 |        0.829 | 0.802 |
| Açık   |      0.738 |        0.52  | 0.608 |
| Örtük  |      0.517 |        0.594 | 0.553 |

|               |   tahmin Normal |   tahmin Açık |   tahmin Örtük |
|:--------------|----------------:|--------------:|---------------:|
| gerçek Normal |            64.7 |           3.7 |            9.7 |
| gerçek Açık   |             8.3 |          17.7 |            8   |
| gerçek Örtük  |            10.3 |           2.7 |           19   |


### Test 421

|        |   Kesinlik |   Duyarlılık |    F1 |
|:-------|-----------:|-------------:|------:|
| Normal |      0.878 |        0.842 | 0.859 |
| Açık   |      0.766 |        0.782 | 0.772 |
| Örtük  |      0.289 |        0.339 | 0.311 |

|               |   tahmin Normal |   tahmin Açık |   tahmin Örtük |
|:--------------|----------------:|--------------:|---------------:|
| gerçek Normal |           239   |          12.7 |           32.3 |
| gerçek Açık   |             3.3 |          63.3 |           14.3 |
| gerçek Örtük  |            30   |           7   |           19   |

## 5. Sonuç

- Genel macro F1, yeni modellerde ve eski modelde benzer: test 421'de 0,62–0,66, test v2.2'de 0,69–0,72.
- Örtük sınıfta hiçbir yeni ayar eski modeli açıkça geçemedi (eski: 0,383 / 0,436). Örtük verisini ikiye katlamak (335 → 606) belirgin fark yaratmadı.
- Yeni modeller örtük dediğinde daha kesin, ama daha az örtük yakalıyor.

## 6. Sınırlılıklar

- Doğrulama kümesi küçük (144, 32 örtük); model seçimi gürültülü. Planlanan 400 örneklik doğrulama kurulmadı.
- Test 421'in 347 örneği iki LLM uzlaşısına, 74'ü insan kararına dayanır; tamamı insan onaylı değildir.
- Test v2.2 etiketleri eğitim verisiyle aynı yöntemle üretildi (yeni modeli kayırabilir); uzlaşılamayan 58 örnek dışarıda.
- Eğitim etiketleri iki LLM uzlaşısıdır. 75 örneklik örtük denetimi sınıf-kör değildi, hata oranı sayılamaz; normal ve açık kabulleri insan denetiminden geçmedi.
- ChatGPT/Claude web arayüzlerinde sıcaklık ve model sürümü sabit değil. A2'de Claude, OffensEval saldırgan örneklerinin %33'üne örtük dedi (A1'de %20).
- Eski modelin yalnız kayıtlı test tahminleri var, doğrulamada ölçülemedi.
- Lisans: OffensEval-TR CC-BY, turkish-toxic-language Apache-2.0 (alt kaynaklar ayrıca kontrol edilmeli); ironi korpusunun lisansı doğrulanamadı.






## 7. Teslim öncesi ek deneyler (22 Aralık)

BERTurk satırlarının hepsi bağlamsız BERTurk, A1 eğitim verisi + ayrışan örtük adayları (0,5 ağırlık), CE, lr 3e-5, 3 seed; ± değerleri popülasyon standart sapmasıdır (ddof=0). Seçim yalnız doğrulamayla.

| Model | Seed | Doğr. macro F1 | Doğr. örtük F1 | Test421 macro F1 | Test421 örtük F1 | Test v2.2 macro F1 | Test v2.2 örtük F1 |
|---|---|---|---|---|---|---|---|
| Kaynak dengeleme: sınıf | 3 | 0.630 ± 0.018 | 0.496 ± 0.058 | 0.646 ± 0.015 | 0.282 ± 0.055 | 0.702 ± 0.007 | 0.371 ± 0.012 |
| Kaynak dengeleme: sınıf + pay | 3 | 0.623 ± 0.024 | 0.498 ± 0.043 | 0.652 ± 0.010 | 0.308 ± 0.025 | 0.688 ± 0.031 | 0.350 ± 0.054 |
| Seçilen ayar + harf tekrarı normalleştirme (3+ → 2) | 3 | 0.615 ± 0.034 | 0.492 ± 0.043 | 0.654 ± 0.009 | 0.327 ± 0.025 | 0.724 ± 0.015 | 0.438 ± 0.042 |
| **NİHAİ MODEL** (seçilen ayar, yeniden eğitilip kaydedildi) | 3 | 0.654 ± 0.029 | 0.543 ± 0.067 | 0.668 ± 0.011 | 0.339 ± 0.014 | 0.724 ± 0.010 | 0.422 ± 0.012 |
| TF-IDF + Logistic Regression (C=1) | 1 | 0.585 | 0.500 | 0.570 | 0.241 | 0.622 | 0.299 |
| TF-IDF + Linear SVM (C=1) | 1 | 0.544 | 0.311 | 0.572 | 0.202 | 0.597 | 0.200 |
| Eski nihai model (v1) | 1 | – | – | 0.659 | 0.383 | 0.702 | 0.436 |

- **Kaynak dengeleme** (kod\29): "sınıf" modunda her kaynağın sınıf dağılımı genel dağılıma ağırlıkla eşitlendi (kaynak sınıf ipucu olmasın diye); "sınıf + pay" modunda ek olarak kaynakların toplam payı karekökle dengelendi. Doğrulamada ikisi de seçilen ayarı geçmedi.
- **Aşırı harf tekrarı**: ön işlemede yoktu (eğitim örneklerinin %3,4'ü, doğrulamanın %4,2'si, testin %3,1'i). 3+ aynı harf 2'ye indirildi (Türkçe çift harfli kelimeler bozulmaz, vurgu korunur). Doğrulamada macro F1'i düşürdü (0,654 → 0,615), TF-IDF'te de fayda yok; nihai modelde kullanılmadı. Kullanıcı etiketleri (@USER), bağlantılar (<URL>) maskelenir; emoji ve noktalama korunur.
- **Klasik temel** (kod\30): TF-IDF kelime 1–2 + karakter 2–5 gram, sınıf dengeli; C doğrulamayla seçildi (0,1–10). BERTurk test 421'de macro F1'de ~0,10 önde.
- **Nihai model** aynı ayarın yeniden eğitimi; GPU belirlenimsizliği nedeniyle önceki koşulardan biraz farklı (test 421 macro 0,647 → 0,668). Dağıtım için doğrulamada en iyi seed (42) kaydedildi: v2\modeller\nihai_yok_norm0_s42.
- **Bağlam deneyi** (Sahra, Colab, 3 seed, doğrulama 144): bağlamlı/bağlamsız macro 0,630 / 0,625 (fark +0,004 ± 0,035), örtük 0,445 / 0,454 (fark −0,009 ± 0,092). Bağlamı olan 43 örnekte fark macro −0,051 ± 0,120, örtük −0,141 ± 0,291. Karıştırma testi (seed 42, 20 tekrar): gerçek bağlam örtük F1 0,526, karıştırılmış 0,488 ± 0,067. 144 örnekteki farkların ± değerleri örneklem standart sapmasıdır (ddof=1). Kazanç gösterilemedi; nihai model bağlamsız. Not: etiketleyiciler bağlamın bir kısmını görmeden karar vermiş olabilir; bu, bağlamın faydasını ölçmeyi zorlaştırır.
- **Soft-label deneyi** zaman nedeniyle yapılmadı (ayrışan adayları 0,5 ağırlıkla eklemek bunun basit bir biçimi).

### Nihai model, test 421'de kaynak bazında (3 seed ortalaması)

| Kaynak | n (0/1/2) | Nihai macro F1 | Nihai örtük F1 | Eski model macro F1 | Eski model örtük F1 |
|---|---|---|---|---|---|
| ironi | 203 (148/16/39) | 0.583 | 0.375 | 0.596 | 0.447 |
| offenseval | 99 (65/20/14) | 0.622 | 0.321 | 0.591 | 0.258 |
| told | 66 (36/27/3) | 0.623 | 0.000 | 0.605 | 0.000 |
| jigsaw | 49 (32/17/0) | 0.611 | 0.000 | 0.584 | 0.000 |

TOLD ve Jigsaw testinde örtük örnek yok denecek kadar az (3 ve 0); bu kaynaklarda macro F1 boş sınıf yüzünden düşük görünür.

### Nihai model: confusion matrix, hata örnekleri ve LIME

Dağıtım seed'i (42) için test 421 ayrıntısı, en emin hatalar ve doğru/kaçırılan/yanlış örtük örneklerin LIME kelime katkıları: `sonuclar\nihai\nihai_test_ayrinti_lime.md` (kod\32). Seed 42 test 421: macro F1 0,653; örtük P 0,299 / R 0,357 / F1 0,325. Karışıklık: Normal [240, 12, 32], Açık [3, 63, 15], Örtük [28, 8, 20].

### YouTube dış testi (22 Aralık)

Veri: Sahra'nın YouTube Data API v3 ile topladığı 150 güncel yorum (ekonomi, futbol, magazin, siyaset, teknoloji; konu başına 30), tek kişi (Sahra) tarafından elle etiketlendi. 8 belirsiz (−1) çıkarıldı, 142 değerlendirildi: 64 Normal, 18 Açık, 60 Örtük. Boş ya da yinelenen satır yok, eğitim verisiyle birebir çakışma yok. Bu küme eğitimde ve model seçiminde kullanılmadı. Dosya: `veri\youtube\youtube_test_150.csv` (orijinali İndirilenler'de); kod\33, kod\35.

| Model | Macro F1 | Normal F1 | Açık F1 | Örtük F1 | Örtük P / R |
|---|---|---|---|---|---|
| BERTurk nihai (3 seed ort.) | 0.505 ± 0.034 | 0.683 ± 0.019 | 0.542 ± 0.053 | 0.288 ± 0.036 | 0.678 ± 0.089 / 0.184 ± 0.024 |
| BERTurk nihai, seed 42 | 0.544 | 0.705 | 0.588 | 0.338 | 0.765 / 0.217 |
| TF-IDF + Logistic Regression | 0.441 | 0.644 | 0.438 | 0.240 | 0.600 / 0.150 |
| TF-IDF + Linear SVM | 0.436 | 0.648 | 0.467 | 0.194 | 0.583 / 0.117 |

Bootstrap %95 aralık (BERTurk seed 42, 2.000 yeniden örnekleme): macro F1 0.45–0.63, örtük F1 0.19–0.47. Açık sınıfında yalnız 18 örnek var; açık F1 çok oynak.

Karışıklık (BERTurk seed 42; satır gerçek):

| gerçek \ tahmin | Normal | Açık | Örtük |
|---|---|---|---|
| Normal | 61 | 1 | 2 |
| Açık | 6 | 10 | 2 |
| Örtük | 42 | 5 | 13 |

Konu bazında (BERTurk seed 42):

| Konu | n | doğruluk | örtük (gerçek) | örtük yakalanan |
|---|---|---|---|---|
| ekonomi | 28 | 0.46 | 14 | 2 |
| futbol | 29 | 0.66 | 14 | 6 |
| magazin | 29 | 0.72 | 8 | 2 |
| siyaset | 30 | 0.50 | 15 | 3 |
| teknoloji | 26 | 0.62 | 9 | 0 |

(Hata örnekleri YouTube kullanıcı yorumları içerdiği için depoya konmadı; raporda yer alır.)
Yorum:
- YouTube'da örtük oranı (%42) eğitim verisindekinden (%10) çok yüksek; dağılım farkı var. Model örtük dediğinde çoğunlukla haklı (kesinlik ~0,68–0,77) ama örtüklerin yalnız ~%20'sini yakalıyor; kaçırdıklarının çoğunu Normal sanıyor.
- BERTurk klasik modellerden yine önde (macro 0,505 vs 0,44), ama tüm modeller tweet tabanlı testlere göre belirgin düşük: alan farkı (YouTube yorumu ↔ tweet) ve güncel konular.
- Etiketler tek kişiye ait ve ikinci etiketleyiciyle karşılaştırılmadı; sınıf başına örnek az (Açık 18), aralıklar geniş.

## 8. YouTube verisini eğitime ekleme deneyi (22.12.2026)

- Eğitime eklenen: ilk YouTube kümesinin belirsiz olmayan 142 yorumu (seed42 dosyası, ağırlık 1). Diğer ayarlar nihai modelle aynı. Model seçimi yine yalnız doğrulama (144).
- Yeni test kümesi: 150 yeni YouTube yorumu (seed43 dosyası, insan etiketi). 13'ü belirsiz (−1), çıkarıldı; 137 örnek kaldı: 64 Normal / 29 Açık / 44 Örtük. human_uncertain işaretli örnek yok.
- Çakışma kontrolü: ilk 150 ile ortak video 0, ortak yorum kimliği 0, yakın tekrar (char 3–5 gram kosinüs ≥ 0,80) 0. Eğitim verisiyle yakın tekrar 0. İlk 150'nin doğrulama/test 421 ile yakın tekrarı 0.

± değerleri popülasyon standart sapmasıdır (ddof=0).

| Model (3 seed) | Doğr. macro | Doğr. örtük | Test421 macro | Test421 örtük | v2.2 macro | v2.2 örtük | YT-yeni macro | YT-yeni örtük |
|---|---|---|---|---|---|---|---|---|
| Nihai (YouTube'suz) | 0.654 ± 0.029 | 0.543 ± 0.067 | 0.668 ± 0.011 | 0.339 ± 0.014 | 0.724 ± 0.010 | 0.422 ± 0.012 | 0.587 ± 0.016 | 0.450 ± 0.046 |
| YouTube 150 eklenmiş | 0.627 ± 0.041 | 0.510 ± 0.088 | 0.629 ± 0.017 | 0.274 ± 0.066 | 0.691 ± 0.010 | 0.372 ± 0.034 | 0.555 ± 0.033 | 0.400 ± 0.082 |

Seed 42 karışıklık matrisi, yeni YouTube testi (satır gerçek, sütun tahmin; Normal/Açık/Örtük):
- Nihai: [57,1,6] / [11,13,5] / [25,1,18]. Örtük P 0,621, R 0,409, F1 0,493.
- YouTube eklenmiş: [57,2,5] / [10,13,6] / [25,2,17]. Örtük P 0,607, R 0,386, F1 0,472.

3 seed ortalaması, yeni YouTube testi: nihai örtük P 0,651 / R 0,348; YouTube eklenmiş örtük P 0,532 / R 0,326.

Yorum: 142 YouTube yorumu eklemek hiçbir kümede iyileşme sağlamadı; doğrulamada da düştü (0,654 → 0,627). Farklar seed oynaklığıyla aynı büyüklükte (yaklaşık 1 standart sapma), bu yüzden "kötüleştirdi" demek yerine "iyileşme görülmedi" demek doğru. Nihai model değişmedi. Mevcut nihai model yeni YouTube kümesinde macro F1 0,587 aldı; ilk YouTube kümesindeki 0,505 sonucu da raporda kalıyor (iki kümede örtük oranı farklı: %32 ve %42). Asıl hata türü değişmedi: örtük yorumların çoğu Normal tahmin ediliyor.
