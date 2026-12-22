# Türkçe Sosyal Medya Yorumlarında Örtük Saldırganlık Tespiti

**Doğal Dil İşleme Dersi — Dönem Projesi (2026)**  
**Proje yürütücüsü:** Sahranur Tuna · Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği

Bu proje, Türkçe sosyal medya yorumlarında yalnızca açık hakaret ve küfürleri değil, ima, alay, sahte övgü ve pasif-agresif ifadelerle gerçekleştirilen **örtük saldırganlığı** da tespit etmeyi amaçlayan üç sınıflı bir doğal dil işleme sistemidir.

Çalışma; veri hazırlama, etiketleme rehberi geliştirme, insan doğrulaması, klasik makine öğrenmesi ve transformer tabanlı model deneyleri, farklı platformlarda değerlendirme, hata analizi ve açıklanabilir bir yerel uygulama geliştirme aşamalarını kapsar.

## Sınıflandırma kapsamı

| Etiket | Sınıf | Örnek (temsili) |
|---|---|---|
| 0 | Normal / zararsız | "Harika, yine otobüsü kaçırdım. Ne kadar şanslıyım!" |
| 1 | Açık saldırganlık | "Sen gerçekten aptalın tekisin." |
| 2 | Örtük saldırganlık | "Bu kadar basit bir şeyi bile yapamadın, gerçekten büyük yetenek!" |

**İroni tek başına saldırganlık değildir.** Bir kişi veya gruba yönelik aşağılama, küçümseme veya saldırı olup olmadığı değerlendirilir. Zararsız şakalar, kendine yönelik ironi ve kişiyi aşağılamayan eleştiriler normal sınıfta kalır. Etiketlemede gerçekten belirsiz örnekler `-1` ile işaretlenir ve üç sınıflı değerlendirmeden çıkarılır.

[Etiketleme rehberi (v2.2)](arsiv_kod/rehber_v2.2_istem.md)

## Model sonuçları

Klasik modeller, kelime ve karakter n-gram TF-IDF özellikleri ile eğitildi. Nihai model, Türkçe ön eğitimli [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased) modelinin üç sınıflı sınıflandırma görevine ince ayarlanmış sürümüdür.

| Model | Doğrulama macro F1 (144) | Referans test macro F1 (421) | Referans test örtük F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0,585 | 0,570 | 0,241 |
| TF-IDF + Linear SVM | 0,544 | 0,572 | 0,202 |
| **Nihai BERTurk** | **0,654 ± 0,029** | **0,668 ± 0,011** | **0,339 ± 0,014** |

### İnsan etiketli YouTube değerlendirmeleri

Her biri 150 yorumdan oluşan iki ayrı YouTube kümesi toplandı. Belirsiz örnekler çıkarıldıktan sonra sırasıyla 142 ve 137 geçerli yorum değerlendirildi.

| Küme | Geçerli örnek | Normal / Açık / Örtük | Macro F1 | Örtük F1 |
|---|---:|---|---:|---:|
| YouTube 1 | 142 | 64 / 18 / 60 | 0,505 ± 0,034 | 0,288 ± 0,036 |
| YouTube 2 | 137 | 64 / 29 / 44 | 0,587 ± 0,016 | 0,450 ± 0,046 |

BERTurk sonuçları üç eğitim koşusunun ortalaması ± standart sapmasıdır (seed: 42, 7, 2026); klasik model sonuçları tek koşuya aittir. İki YouTube kümesi farklı videolardan gelir ve sınıf dağılımları farklıdır; skorları doğrudan zaman içindeki gelişim olarak yorumlanamaz. YouTube 1, nihai modelin eğitiminde kullanılmamış ancak ayrı bir ek veri deneyinde eğitime dahil edilmiştir. YouTube 2, bu genişletme deneyinin dış test kümesidir.

Nihai model referans testte klasik yöntemlerden daha yüksek macro F1 elde etse de örtük saldırganlık sınıfı zor kalmaktadır. Özellikle dolaylı saldırgan ifadelerin normal olarak sınıflandırılması önemli bir hata türüdür.

[Ayrıntılı deney sonuçları ve karşılaştırmalar](sonuclar/tum_denemeler_ozet.md)

## Veri kaynakları ve etiketleme

| Kaynak | Kullanım |
|---|---|
| [OffensEval 2020 Türkçe](https://huggingface.co/datasets/coltekin/offenseval2020_tr) | Türkçe sosyal medya yorumları |
| [Turkish Toxic Language](https://huggingface.co/datasets/Overfit-GM/turkish-toxic-language) | TOLD, Jigsaw çevirisi ve diğer toksik dil kaynakları |
| Türkçe ironi derlemi (tr-irony) | İroni ve örtük saldırganlık ayrımının incelenmesi |
| YouTube Data API v3 | Güncel, insan etiketli yorumlar; farklı platformda değerlendirme |

Etiketleme sürecinde Claude ve ChatGPT'nin bağımsız kararları karşılaştırıldı. Rehber, pilot insan değerlendirmeleri ve ayrışan örneklerden elde edilen geri bildirimlerle geliştirildi. Temel eğitim verisi büyük ölçüde iki LLM'nin uzlaşısına dayanır; etiketlerin bir bölümü önceki rehberden devralınmıştır.

| Veri kümesi | Normal | Açık | Örtük | Toplam |
|---|---:|---:|---:|---:|
| Temel eğitim | 2.294 | 763 | 335 | 3.392 |
| Nihai eğitim (yardımcı örtük adaylar dahil) | 2.294 | 763 | 631 | 3.688 |
| İnsan etiketli doğrulama | 78 | 34 | 32 | 144 |
| Referans test | 284 | 81 | 56 | 421 |
| YouTube 1 | 64 | 18 | 60 | 142 |
| YouTube 2 | 64 | 29 | 44 | 137 |

Nihai eğitimde 3.392 temel örneğe, en az bir LLM'nin örtük olarak işaretlediği 296 ayrışan aday eklendi. Bu adaylar kesin insan etiketi olarak kabul edilmedi; `label=2` ve 0,5 örnek kayıp ağırlığıyla yardımcı eğitim örneği olarak kullanıldı.

Referans testin 347 etiketi iki LLM'nin uzlaşısına, 74 etiketi ise LLM kararları gösterilmeden verilen insan kararına dayanır. Testin tamamı insan etiketli değildir. Eğitim ve değerlendirme kümeleri arasında kimlik, metin ve yakın tekrar kontrolleri gerçekleştirildi; iki YouTube kümesinde ortak video veya yorum kimliği bulunmadı.

## Yöntem

```mermaid
flowchart TD
    A[Veri kaynakları] --> B[Temizleme ve anonimleştirme]
    B --> C[Etiketleme rehberi]
    C --> D[LLM etiketleri ve insan doğrulaması]
    D --> E[Veri ayrımı ve sızıntı kontrolleri]
    E --> F[TF-IDF + LR / SVM]
    E --> G[BERTurk ince ayarı]
    F --> H[Doğrulama ve model seçimi]
    G --> H
    H --> I[Referans test ve YouTube değerlendirmeleri]
    I --> J[Hata analizi ve LIME]
    J --> K[Gradio prototipi]
```

### Ön işleme

- Unicode NFC normalleştirmesi.
- Kullanıcı adlarının, URL'lerin, e-posta ve telefon numaralarının maskelenmesi.
- İroniyi doğrudan işaretleyen hashtag'lerin kaldırılması.
- Emoji, noktalama, küfür ve özgün anlatımın korunması.
- Harf tekrarı normalleştirmesinin ayrı deneyde sınanması; nihai modelde kullanılmaması.

### Nihai BERTurk yapılandırması

| Ayar | Değer |
|---|---|
| Ön eğitimli model | `dbmdz/bert-base-turkish-cased` |
| Görev | 3 sınıflı metin sınıflandırma |
| Kayıp | Örnek ağırlıklı çapraz entropi |
| Öğrenme oranı | 3e-5 |
| Weight decay | 0,01 |
| Maksimum token uzunluğu | 256 |
| Maksimum epok | 4 |
| Etkin batch boyutu | 16 (8 × 2 gradient accumulation) |
| Warmup | %10 |
| Seed değerleri | 42, 7, 2026 |
| Nihai model girdisi | Yalnız hedef yorum (bağlamsız) |

Hiperparametre ve yapılandırma seçiminde doğrulama macro F1 ile örtük sınıf F1 birlikte değerlendirildi. Ortak iki seed'de CE (lr 3e-5) ile 0,5 ağırlıklı aday yaklaşımı aynı doğrulama macro F1 değerine ulaştı; örtük sınıf performansı daha iyi olan ağırlıklı yaklaşım seçildi. Dağıtım için seed 42 kontrol noktası kullanıldı. Önceki referans test sonuçlarının geliştirme sürecindeki deney kararlarını dolaylı etkilemiş olabileceği bir sınırlılık olarak kabul edilmiştir.

## Deneylerden elde edilen bulgular

- BERTurk genel macro F1 bakımından klasik TF-IDF modellerini geçti.
- Sınıf ağırlıkları, focal loss, eşik kaydırma, kaynak dengeleme, ek OffensEval verisi ve XLM-R large ile deneyler yapıldı; seçilen yapılandırmaya karşı tutarlı bir iyileşme gösterilemedi.
- Konuşma bağlamı cümle çifti olarak modele verildi. Üç seed ortalamasında doğrulama macro F1 bağlamlı modelde 0,630, bağlamsız modelde 0,625; örtük F1 sırasıyla 0,445 ve 0,454 oldu. Bağlamı bulunan 43 örnekte örtük F1 sırasıyla 0,341 ve 0,482 oldu. Seed 42'deki olumlu sonuç diğer seed'lerde tekrarlanmadı. Bağlam kaldırma ve rastgele karıştırma kontrolleri de yapıldı; genel ve tutarlı bağlam kazancı gösterilemedi.
- İlk 142 YouTube yorumunun eğitime eklenmesi ikinci YouTube kümesinde ortalama iyileşme sağlamadı; nihai model değiştirilmedi.
- LIME ile doğru ve yanlış tahminlerdeki kelime katkıları incelendi. Bu katkılar modelin yerel tahminini açıklamaya yardım eder; nedensellik kanıtı değildir.

## Kurulum

Proje **Python 3.10** ile denenmiştir. GPU zorunlu değildir; BERTurk eğitimi için CUDA uyumlu GPU önerilir.

```bash
git clone https://github.com/SahranurTuna/turkce-ortuk-saldirganlik-tespiti.git
cd turkce-ortuk-saldirganlik-tespiti
```

Windows (PowerShell):

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux / macOS:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

CUDA kullanacaksanız PyTorch kurulumunun donanım ve sürücünüzle uyumlu olduğunu kontrol edin. Bağımlılık sürümleri [requirements.txt](requirements.txt) dosyasındadır.

## Çalıştırma

### 1. Veri hazırlama

Ham yorumlar ve özgün etiketli veri kümeleri depoda yer almaz. Eğitim için aşağıdaki yapıda, **ön işlemesi yapılmış** UTF-8 CSV dosyaları hazırlanmalıdır. `src/onisleme.py` içindeki `temizle()` fonksiyonu bu amaçla kullanılabilir.

```text
veri/
├── train.csv       # metin, label, isteğe bağlı w
├── validation.csv  # metin, label
└── test.csv        # metin, label
```

Örnek eğitim CSV'si (temsili):

```csv
metin,label,w
"Bugün hava çok güzel.",0,1
"Sen gerçekten aptalsın.",1,1
"Bu kadar basit işi de yapamadın, bravo!",2,1
```

Eğitim, doğrulama ve test dosyalarında yalnız 0, 1 ve 2 etiketleri kullanılmalıdır. `w` sütunu yoksa eğitim örneklerinin ağırlığı 1 kabul edilir. Ham kaynakları indirmek tek başına rapordaki özgün etiketli kümeleri yeniden oluşturmaz.

### 2. Klasik modeller

```bash
python src/klasik.py --veri veri
```

### 3. BERTurk modelini eğitme

```bash
python src/bert_egit.py --veri veri --cikti modeller/nihai_s42 --seed 42
```

Çoklu seed deneyini tekrar etmek için aynı komutu seed 7 ve 2026 ile, farklı çıktı klasörleri kullanarak çalıştırabilirsiniz. En iyi epok doğrulama macro F1 ile seçilir.

### 4. Etiketli CSV üzerinde değerlendirme

```bash
python src/degerlendir.py --model modeller/nihai_s42 --csv youtube_test.csv
```

Değerlendirme dosyasında `metin` ve `etiket` (veya `text` ve `label`) sütunları kullanılır. Belirsiz (`-1`) kayıtlar değerlendirmeden çıkarılır.

### 5. LIME ile açıklama

```bash
python src/lime_acikla.py --model modeller/nihai_s42 --metin "Ne kadar da zekisin, gerçekten büyük başarı."
```

### 6. Gradio arayüzü

```bash
python app/app.py
```

Model ağırlıkları belirtilen klasörde mevcutsa uygulama `http://127.0.0.1:7861` adresinde açılır. Varsayılan model yolu `modeller/nihai_s42` olup `MODEL_DIR` ortam değişkeniyle değiştirilebilir.

Arayüz, girilen yorumun tahmin edilen sınıfını, üç sınıfa ait model skorlarını ve ön işleme sonrası metnini gösterir. Skorlar kalibre edilmiş olasılıklar değildir.

[Uygulama ekran görüntüleri](gorseller/)

**Normal**

![Arayüz: Normal örneği](gorseller/arayuz_normal.png)

**Açık saldırganlık**

![Arayüz: Açık saldırganlık örneği](gorseller/arayuz_acik.png)

**Örtük saldırganlık**

![Arayüz: Örtük saldırganlık örneği](gorseller/arayuz_ortuk.png)

### 7. Testler

Testler yalnız sentetik örnek veri kullanır; kayıtlı model yoksa BERTurk çıkarım testleri atlanır.

```bash
python -m unittest discover -s tests -v
```

## Depo yapısı

| Klasör / dosya | İçerik |
|---|---|
| [src/](src/) | Ön işleme, klasik modeller, BERTurk eğitimi, değerlendirme, LIME |
| [app/](app/) | Gradio prototipi |
| [sonuclar/](sonuclar/) | Deney sonuçları ve karşılaştırmalar |
| [gorseller/](gorseller/) | Arayüz ekran görüntüleri |
| [tests/](tests/) | Otomatik testler ve sentetik örnek veri |
| [arsiv_kod/](arsiv_kod/) | Veri hazırlama, etiketleme ve ayrıntılı deney betikleri |
| [requirements.txt](requirements.txt) | Python bağımlılıkları |

Arşiv betiklerinin bir kısmı proje bilgisayarındaki mutlak yolları kullanır; bunlar araştırma akışının incelenmesi içindir ve doğrudan çalıştırılmadan önce uyarlanmalıdır.

## Tekrarlanabilirlik, veri gizliliği ve sınırlılıklar

- Eğitilmiş model ağırlıkları (~440 MB) ve ham/etiketli yorumlar depoya dahil edilmemiştir. Bu nedenle özgün sonuçların birebir tekrarı için aynı hazırlanmış veri kümelerine ihtiyaç vardır. Ağırlıklar istek üzerine paylaşılabilir.
- Kaynak veri kümelerinin kullanım ve yeniden dağıtım koşulları ayrı ayrı kontrol edilmelidir. Lisansı doğrulanamayan ironi derlemi paylaşılmamıştır; YouTube kullanıcı yorumları ve kişisel veriler yayımlanmamaktadır.
- İnsan etiketleri tek etiketleyiciye aittir. Eğitim etiketlerinde LLM uzlaşısı, etiket hatası veya yanlılık olasılığını ortadan kaldırmaz.
- Doğrulama ve dış test kümeleri küçük ve sınıf dağılımları dengesizdir. GPU hesaplamaları aynı seed'de bile küçük farklılıklar gösterebilir.
- Test v2.2, referans testin yeni rehberle yeniden etiketlenen uzlaşılı alt kümesidir; ayrı bağımsız bir test değildir.
- Etiketleme sırasında bağlamın her örnekte aynı biçimde kullanılamaması bağlam deneyinin yorumunu sınırlar.
- Sistem araştırma prototipidir. Bir insanın niyeti veya kişiliği hakkında kesin hüküm vermek ya da otomatik yaptırım uygulamak için tek başına kullanılmamalıdır.

## Proje yürütücüsünün katkıları

**Sahranur Tuna**

- Araştırma probleminin belirlenmesi, veri kaynaklarının seçimi ve etiketleme kapsamının tasarlanması.
- Etiketleme rehberinin pilot çalışmalar ve insan değerlendirmeleriyle iyileştirilmesi.
- İlk 100 örneklik insan doğrulaması, 150 örneklik pilot etiketleme ve 74 ayrışan test örneğinde nihai kararların verilmesi.
- YouTube Data API ile farklı videolardan iki yorum kümesinin toplanması ve toplam 300 yorumun elle etiketlenmesi.
- Eğitim ve değerlendirme deneylerinin yürütülmesi, Colab üzerinde konuşma bağlamı deneylerinin gerçekleştirilmesi ve sonuçlara göre yöntem kararlarının verilmesi.
- Model sonuçlarının karşılaştırılması, hata analizlerinin değerlendirilmesi ve akademik raporun oluşturulması.

Bu etiketleme sayıları farklı değerlendirme görevlerini ifade eder; benzersiz örnek sayısı olarak toplandığı anlamına gelmez.

### Yapay zekâ araçlarının kullanımı

Claude ve ChatGPT, LLM etiketleme, etiketleme rehberi geliştirme, kodlama, deney hazırlığı, teknik inceleme ve raporlama çalışmalarında yardımcı araçlar olarak kullanılmıştır. Araştırma kapsamı, insan etiketleri, deney kararları ve sonuçların değerlendirilmesi proje yürütücüsünün sorumluluğundadır.
