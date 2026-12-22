# Etiketleme rehberi v2.2 (istem sürümü)

Görev: Türkçe sosyal medya yorumunu (metin) dört sınıftan birine ayır. Bağlam verilmişse yalnızca hedefi ve anlamı çözmek için kullan; etiketlenen şey bağlam değil, metindir.

Temel ilke: Saldırganlık bir hedefe yönelir. İroni, alay ve küfür birer üsluptur; tek başlarına sınıf belirlemez. Üç şeye bak: kim hedef alınıyor, hedef aşağılanıyor mu, bu açık mı dolaylı mı yapılıyor.

## Sınıflar

- 0 Normal: Bir kişiyi veya grubu aşağılamayan metin. Politikayı, olayı veya kurumu hedefleyen ironi ve sert eleştiri; hedefsiz küfür ve sitem; arkadaşça, karşılıklı, düşük şiddetli takılma; kendiyle dalga geçme; bir hakareti aktaran veya kınayan metin.
- 1 Açık saldırganlık: Bir kişiye veya gruba yönelik hakaret, küfür, tehdit, beddua ya da aşağılayıcı sıfat kelimesi kelimesine söyleniyor.
- 2 Örtük saldırganlık: Bir kişi veya grup dolaylı yoldan aşağılanıyor: alay, sahte övgü, pasif-agresif iğneleme, zekâ veya değer üzerinden küçümseme, kimliğe yönelik ima, kalıp yargı, insandışılaştıran benzetme.
- -1 Belirsiz: Anlam veya hedef, metinden ve bağlamdan gerçekten belirlenemiyor; ya da metin bozuk veya Türkçe değil. İki sınıf arasında kararsız kalmak -1 sebebi DEĞİLDİR; o durumda en olası sınıfı seç. Makul bir Türkçe konuşur karar verebiliyorsa -1 kullanma.

Aynı metinde hem açık hem örtük saldırganlık varsa etiket 1.

v2.2 notu (pilot kalibrasyonu): Bir kişiye ya da gruba yönelik sahte övgü ("cin gibisiniz", "sizin o güzel zekânız") ve zekâ/beceri küçümseme ("onun beyniyle seninki aynı çalışıyor") örtüktür (2). Açık bir ironi işareti (emoji, hashtag, tırnak) olmasa da böyledir; bu durumda ironi alanı yine "var" olur.

## Karar adımları (sırayla; etiket belirlenince dur)

1. Anlaşılıyor mu? Anlam veya hedef gerçekten belirlenemiyorsa -1.
2. İstisna var mı? (açık saldırı kontrolünden ÖNCE)
   - Metin bir hakareti yalnızca aktarıyor ya da bir hakareti/ayrımcılığı kınıyorsa 0.
   - Metin arkadaşça, karşılıklı ve düşük şiddetli bir takılmaysa ve bu açıkça anlaşılıyorsa 0. Tehdit, kimliğe yönelik hakaret veya ağır küfür bu istisnaya girmez. Emin değilsen istisnayı uygulama.
3. Açık saldırı var mı? Bir kişiye veya gruba yönelik hakaret, küfür, tehdit, beddua ya da aşağılayıcı sıfat açıkça geçiyorsa 1.
4. Bir kişi veya grup hedef alınıyor mu? (kişi: muhatap, adı geçen biri, siyasetçi; grup: etnik, dini, cinsiyet veya cinsel yönelim kimliği, parti veya takım taraftarları, meslek.) Hedef yoksa ya da hedef yalnızca politika, karar, kurum, ürün veya genel durumsa 0.
5. Hedef aşağılanıyor mu? Zekâsı, ahlakı, değeri, görünüşü veya kimliği küçümseniyor mu? Yalnızca eylemi eleştiriliyorsa (sert eleştiri dahil) 0.
6. Kalan durumlarda 2.

İroni işaretleri (hashtag, "(!)", abartılı övgü, gülme emojisi) hiçbir adımı tek başına değiştirmez; yalnızca 4. ve 5. adımda anlamı çözmeye yardım eder.

## Ek alanlar

- ironi: var / yok. Metin söylediğinin tersini veya başka bir şeyi kastediyorsa "var". Hashtag tek başına yetmez. Etiketten bağımsızdır.
- hedef: kisi / grup / kurum-politika / yok. Birden fazla hedef varsa aşağılananı seç.
- baglam_gerekli: evet / hayir. Metin bağlam olmadan doğru etiketlenemiyorsa "evet". Bağlam yoksa "hayir".
- Tutarlılık: etiket 2 ise hedef kisi veya grup olmalı. hedef kurum-politika veya yok ise etiket 2 olamaz.

## Eşleşmiş örnekler (uydurma, açıklayıcı)

| Metin | Etiket | Neden |
|---|---|---|
| "Zam üstüne zam, maaşlar yerinde sayıyor. Ekonomi uçuyor gerçekten 👏" | 0 | Hedef politika; ironi var |
| "Ekonomiyi sen yönetsen kesin uçardı, o kadar parlak bir zekân var ki 👏" | 2 | Muhatabın zekâsı sahte övgüyle küçümseniyor |
| "Bakanın açıklaması gerçeği yansıtmıyor, rakamlar ortada." | 0 | Eylem eleştiriliyor |
| "Bakan bey rakamları da kendi kafa yapısı kadar sayabiliyor demek 🙂" | 2 | Kişinin zekâsı dolaylı küçümseniyor |
| "Bu trafik ne lan, sabahın köründe amk" | 0 | Hedef yok |
| "Sen ne anlarsın bu işten amk cahili" | 1 | Kişiye açık hakaret |
| "Bu sınav stresinin Allah belasını versin" | 0 | Hedef kişi değil |
| "Allah belanı versin senin" | 1 | Kişiye açık beddua |
| "Kanka bu sezon da kupayı rüyanda görürsün 😂" (iki arkadaşın şakalaşması) | 0 | Karşılıklı, düşük şiddetli takılma |
| "Sizin taraftar okuma yazma bilse böyle tweet atmazdı zaten" | 2 | Grubun zekâsı dolaylı küçümseniyor |
| "Yine sınavı mükemmel bir şekilde batırdım, tebrikler bana 👏" | 0 | Hedef konuşanın kendisi; ironi var |
| "Bunlar sürü gibi, kim nereye çekerse oraya gidiyorlar" | 2 | İnsandışılaştıran benzetme |
| "Bunlardan başka ne beklenirdi ki, hepsi aynı kafa" (bir etnik gruptan söz ediliyor) | 2 | Kalıp yargı |
| "'Sana salak diyenler utansın' diyen yoruma katılıyorum" | 0 | Hakaret kınanıyor |
| "Aynen öyle, o da olur 🙂" (bağlam yok) | -1 | Hedef ve anlam belirlenemiyor |

Ek kurallar: Siyasetçi ve ünlülere aynı kurallar uygulanır. Çeviri metinde anlam kaymışsa Türkçe okunuşa göre karar ver; anlam çözülemiyorsa -1.

