# Meraklı Model

**Görüntü dil modelleri (VLM) bir görsele bakıp insan gibi merak edebilir mi?**

Bu proje, bir VLM'in bir görüntüden doğan ama cevabı görüntüde bulunmayan **merak soruları** üretmesini hedefler. Amaç soruyu cevaplamak değil, doğru soruyu sormaktır.

> Merak, görünenin ötesini arzulamaktır.

Örnek: Ata binen bir kızın fotoğrafında "At ne renk?" bir merak sorusu değildir, çünkü cevap görüntüde. "Kız bu atla ne zamandır birlikte?" ya da "Buraya gelmeden önce ne yapıyorlardı?" görüntüden doğar, ama cevabı görüntüden çıkmaz.

---

## Yaklaşım

Proje bir **teacher → student** yapısı üzerine kurulu:

1. Büyük bir VLM (**teacher**) görsellere merak soruları üretir.
2. Küçük, açık bir model (**student**, `google/gemma-3-4b-it`) bu sorularla LoRA ile ince ayarlanır.
3. Üretilen sorular, merak tanımına göre puanlayan bir **LLM judge** ve tamamlayıcı otomatik metriklerle değerlendirilir.

Karşılaştırma için ikinci bir veri kaynağı da kullanılır: insanların yazdığı soruları içeren VQG veri setinin Türkçe çevirisi (**VQG-tr**).

---

## İyi bir merak sorusu nedir?

| Özellik | Açıklama |
|---|---|
| **Görüntüye bağlı** | Görüntüdeki somut bir kişi, nesne, olay ya da ayrıntıdan doğar. Her görsele sorulabilecek genel sorular zayıftır. |
| **Cevap görüntüde yok** | Renk, sayı, nesne ya da görünen eylem gibi doğrudan görülebilen bilgiler sorulmaz. |
| **Gerçek bir bilgi boşluğu** | Neden, amaç, öncesi/sonrası, ilişki, duygu gibi görünmeyen bağlamı sorar. Tek bir bilinmeyen cevabı olan sorular da geçerlidir. |
| **Varsayımda bulunmaz** | Görüntüde olmayan bir kişi, nesne ya da olay varmış gibi sorulmaz. Model kendi uydurduğu açıklamaları soruya gömmez ("… mi, yoksa … mi?"). |
| **Sahneyi anlamaya katar** | Yalnızca ad, marka, tarih ya da teknik ayrıntı soran sorular sahneyi anlamaya az katkı sağlar. |
| **Doğal, kısa ve çeşitli** | Doğal Türkçe, kısa sorular; aynı görselin soruları birbirinin tekrarı değildir. |

---

## Pipeline

### 1. Teacher adaylarının karşılaştırılması

Sabit bir benchmark üzerinde aday modellerin ürettiği sorular karşılaştırılır.

- **Benchmark:** 100 görsel (40 COCO, 30 Flickr30K, 30 ADE20K). Görseller bir kez seçilir, en uzun kenarı 1024 px olacak şekilde JPEG olarak kaydedilir; her görselin SHA-256 özeti manifest'e yazılır ve her açılışta doğrulanır. Tüm modeller aynı dosyaları görür.
- **Adaylar:** Gemini 2.5 Pro, GPT-6.1 Luna, GPT-6.1 Sol (OpenRouter API).
- **Üretim:** Her model, her görsel için aynı prompt ve aynı ayarlarla 3 soru üretir.
- **Ölçüler:** Sözcüksel ve anlamsal çeşitlilik (Self-BLEU, MPNet), görsel ve metin retrieval (CLIP).

### 2. Teacher verisinin üretimi

- **Kaynak:** Open Images V7 `train` bölümü. Validation ve test bölümleri hiç kullanılmaz. Her görselin lisans, yazar ve kaynak sayfa bilgisi kaydedilir.
- **Görsel işleme:** En uzun kenar en fazla 896 px, kırpma yok. Teacher, validasyon modeli ve student aynı baytları görür; teacher öğrencinin göremeyeceği ayrıntıları görmez.
- **Validasyon:** Gemini Flash-Lite her görselin soru üretmeye uygun olup olmadığına karar verir.
- **Üretim:** Teacher (Gemini 3.8 Flash) her uygun görsel için 3 soru üretir. Çağrılar Batch API ile yapılır.
- **Kapı ve metrikler:** Her set için MPNet set içi benzerlik ve CLIP grounding hesaplanıp kaydedilir. Kapı şu anda kalibrasyon modunda; eşik uygulanmaz.
- Kabul ve red kararları kayıtlıdır. Karar verilmiş bir görsel bir daha indirilmez ve API'ye gönderilmez.

### 3. Bölme

- Sabit bir test seti (100 görsel) ve validation seti (50 görsel). Test seti her koşulda aynıdır.
- Eğitim örnekleri sabit bir sırayla verilir; böylece her checkpoint tam olarak ilk N örneği görmüş olur ve farklı veri miktarları karşılaştırılabilir.
- Bölme `splits/split_v1/` altında durur ve bütün koşularda ortaktır. İlk SFT koşusu (`sft_main_tek_kosu_s42`) bölmeyi doğrudan buradan okur. Sonraki koşular (`sft_prompt_denemesi2_250-500_s42`, `sft_vqg_tr_…_s42`) test ve val görsellerini aynı bölmeden alır, kendi train listelerini eğitim sırasında bundan türetir.

### 4. SFT

| Öğe | Değer |
|---|---|
| Student | `google/gemma-3-4b-it` |
| Yöntem | LoRA (r 16, α 32, dropout 0.05), yalnızca dil modeli katmanları; görsel kodlayıcı ve projektör donuk |
| Yönerge (eğitim = test) | `Bu görsel hakkında 3 merak sorusu sor.` |
| Hedef çıktı | Numaralı 3 satır: `1. …\n2. …\n3. …` |
| Kayıp | Yalnızca asistan cevabı üzerinde; görsel, yönerge ve padding maskeli |
| Checkpoint'ler | Ör. 250 / 500 / 1000 örnek |
| Test üretimi | Greedy, en fazla 256 token |

Eğitim tam deterministik ayarlarla yapılır (seed'ler, deterministik CUDA algoritmaları, TF32 kapalı) ve aynı batch üzerinde gradyan determinizmi test edilir. Bit düzeyinde aynılık aynı GPU türü ve aynı kütüphane sürümleri için geçerlidir.

### 5. VQG-tr: insan soruları

VQG veri setindeki ölü bağlantılar elenir, sorular Türkçeye çevrilir ve veri seti Hugging Face'e yüklenir (`scubukov/vqg-tr`). Bu veri iki amaçla kullanılır:

- Teacher verisine alternatif bir SFT veri kaynağı olarak (aynı eğitim kodu, aynı test seti).
- Judge'ın geçerliliğini sınamak için: VQG test bölümündeki insan kalite puanlarıyla judge puanları karşılaştırılır.

### 6. Değerlendirme

Bütün koşullar (teacher, base model, SFT checkpoint'leri) aynı test görsellerinde, aynı temizlik kurallarıyla değerlendirilir.

| Ne ölçülüyor? | Ölçüm |
|---|---|
| Biçim | 3 soru, giriş metni, `?` ile bitme, set içi birebir tekrar, uzunluk |
| Teacher'a benzerlik | chrF++ (teacher'ın 3 sorusu çoklu referans), şans tabanı çıkarılarak |
| Set içi benzerlik | MPNet ikili kosinüs (ortalama ve en yüksek) |
| Görsele aitlik | CLIP: sorunun kendi görselini 100 görsel arasında bulması (R@1, R@5, MRR) |
| Merak tanımına uygunluk | LLM judge, 5 ölçüt (aşağıda) |

**Judge ölçütleri** (görsel + setin 3 sorusu; koşul adı gizli; çıktı yalnızca JSON):

| Ölçüt | Aralık | Ne sorar? |
|---|---|---|
| `gecersiz_onkabul` | 0–2 | Sorunun öncülleri fotoğrafta görülüyor mu? (düşük iyi) |
| `bosluk_derinligi` | 0–2 | Cevap görselde mi, yoksa görünmeyen bir bilgi mi soruluyor? |
| `anlam_katkisi` | 0–2 | Cevap sahneyi anlamaya ne kadar katkı sağlar? |
| `merak_uyandirma` | 1–3 | Bakan biri cevabı ne kadar öğrenmek ister? |
| `genel_puan` | 1–5 | Tanımın bütünü, doğallık ve kısalık dahil |

Ortalamalar görsel düzeyinde bootstrap ile %95 güven aralığıyla, teacher'la farklar eşli olarak raporlanır. Kalite iddiaları judge'a dayanır; otomatik metrikler tamamlayıcıdır.

---

## Tekrarlanabilirlik ilkeleri

- Her çıktı, hangi prompt (SHA-256 özeti), manifest, model ve ayarla üretildiğini kaydeder. Kimlik uyuşmazsa kayıtlı çıktıların üzerine yazılmaz; işlem durur.
- Görseller tek bir kez kaydedilir ve hash'le doğrulanır; eğitim, test, judge ve metrikler aynı dosyaları okur.
- Kullanılan görseller kayıt dosyalarında tutulur; yeni bir set eski görselleri tekrar seçmez, test görselleri eğitime girmez.
- Judge prompt'u ve sonuçları sürümlüdür; farklı judge sürümlerinin puanları birbiriyle karşılaştırılmaz.
- Model sürümleri, kütüphane sürümleri, GPU türü ve API ayarları sonuçlarla birlikte saklanır.

---

## Sınırlılıklar

- **Judge ile teacher aynı aileden (Gemini).** Judge teacher sorularını kayırabilir.
- **Gizli bilgi:** Teacher ve judge görseldeki yazıyı okuyabilir ya da görseli eğitim verisinden tanıyabilir. Bu yüzden öncül geçerliliği doğruluğa göre değil, görselden çıkarılabilirliğe göre tanımlanır.
- **Judge'ın insanla uyumu sınırlı ölçüldü.** VQG'nin insan puanları bu projenin merak tanımıyla aynı şeyi ölçmüyor.
- **Otomatik metrikler merakı ölçmez.** Teacher'a benzerlik ve retrieval, judge puanlarıyla zayıf ilişkili.
- **Alan farkı:** VQG-tr eğitim görselleri (COCO, Bing, Flickr) ile test görselleri (Open Images) farklı dağılımlardan gelir.
- **Dil:** Sorular Türkçe; modellerin Türkçe akıcılığı sonuçları etkileyebilir.
- **Örneklem:** Test seti 100 görsel; küçük farklar istatistiksel olarak ayrışmayabilir.

---

## Dokümanlar

| Dosya | İçerik |
|---|---|
| [`docs/sft_ve_degerlendirme_pipeline.md`](docs/sft_ve_degerlendirme_pipeline.md) | Pipeline'ın ayrıntılı tarifi: notebook'lar, ayarlar, bölme, SFT, değerlendirme, VQG-tr zinciri |
| [`docs/degerlendirme_v1_plani.md`](docs/degerlendirme_v1_plani.md) | Değerlendirme ve judge tasarımının gerekçeleri |
| [`docs/bulgular_ve_kararlar.md`](docs/bulgular_ve_kararlar.md) | Deney sonuçları ve alınan kararlar |
