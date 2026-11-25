# Meraklı Model · SFT ve Değerlendirme Pipeline'ı (v2: mevcut durum)

*25 Kasım 2026 · Bu sürüm, 10 Kasım taslağının yerine geçer. Drive'daki çalışan notebook'lardan (`Colab Notebooks/`) okunarak yazıldı; tasarım önerisi değil, **kodda olan** davranıştır. Judge'ın tasarım gerekçeleri için: `claude/degerlendirme_v1_plani.md`. Sonuçlar ve kararların geçmişi: `claude/bulgular_ve_kararlar.md`.*

---

## 0. Notebook haritası

```
TEACHER VERİSİ                         VQG-tr VERİSİ (insan soruları)
v17_openimages_batch_dataset_          vqg_olu_link_eleme_v7  → vqg/canli/{*.csv, images/}
  generation → runs/<run>/             vqg_ceviri_v1          → ceviri/vqg/*.csv (+ questions_tr)
                                       vqg_tr_hf_yukle_v1     → HF scubukov/vqg-tr (paylaşım; eğitim buradan okumaz)
                                       vqg_sft_veri_hazirla_v3 → runs/vqg_tr_v1/
                 \                       /
                  →  merakli_model_sft_main  (run_adi ile seçilir)  →  sft/runs/<koşu>/, eval/<koşul>/outputs.jsonl
                                       ↓
                     merakli_model_degerlendirme_v2  →  eval/<rapor>/, eval/judge_v1/ (ortak önbellek)

YAN ÇALIŞMA: vqg_judge_insan_karsilastirma_v1 → eval/judge_v2_vqg_insan/
```

| Notebook | Rolü | Durum |
|---|---|---|
| `merakli_model_v17_openimages_batch_dataset_generation` | Teacher verisi (Open Images → validasyon → 3 soru) | Kullanımda |
| `merakli_model_sft_main` | **Tek SFT notebook'u.** Her veri kaynağı için aynı kod; sadece `run_adi` ve `checkpointler` değişir | Kullanımda |
| `merakli_model_sft_runs_evalutaion` | `sft_main_tek_kosu_s42` için ayrı test üretimi (eğitim oturumu OOM verdiği için) | Tek seferlik |
| `merakli_model_degerlendirme_v2` | **Güncel değerlendirme.** Ayar yalnızca `rapor`, `modeller`, `judge_calistir` | Kullanımda |
| `merakli_model_degerlendirme_v1` | rapor_v1'i üretti; **18 Kasım'da judge_v2 / rapor_v2 denemesine çevrildi** (bkz. §7) | Arşiv / judge geliştirme |
| `vqg_*` (4 notebook) | VQG'yi Türkçe SFT verisine çeviren zincir (§8) | Kullanımda |
| `merakli_model_sft_vqgtr` | VQG SFT'si: sft_main'in eğitim hücreleri + HF'den veri hazırlama, VQG'nin kendi val'i (§8) | VQG için kullanılacak |
| `vqg_judge_insan_karsilastirma_v1` | Judge'ı VQG insan puanlarına karşı sınar (§9) | Tamamlandı (24 Kasım) |
| `merakli_model_metrik_referansi_ve_bolme_v1` | `split_v1`'i üretti | Tek seferlik |

---

## 1. Bütün koşulların paylaştığı sözleşme

Bunlardan biri değişirse koşular birbiriyle karşılaştırılamaz.

| Öğe | Değer |
|---|---|
| Öğrenci | `google/gemma-3-4b-it` |
| Kısa yönerge (eğitim = test) | `Bu görsel hakkında 3 merak sorusu sor.` |
| Hedef biçim | `1. …\n2. …\n3. …` (soru sırası veri setindeki gibi) |
| Görsel işleme (`prepare()`, v17) | `ImageOps.exif_transpose` → RGB → kırpma yok → `thumbnail((896, 896))` → JPEG kalite 88 → `runs/<run>/images/<image_id>.jpg`. Eğitim, test, judge ve CLIP bu dosyaları okur. Gemma işlemcisi bunları 896×896'ya getirir (pan & scan kapalı). |
| `dataset.jsonl` asgari alanları | `image_id`, `questions` (3 soru), `image_file` (`images/<id>.jpg`) |
| Test seti | `splits/split_v1/split.json` → `test`: 100 Open Images görseli; görseller ve teacher soruları `runs/teacher_openimages_batch_v1/`'den |
| Test üretimi | greedy (`do_sample=False`), `max_new_tokens=256`, batch 2, sol padding |
| Test çıktısı | `eval/<koşul>/outputs.jsonl` → `{"image_id", "raw", "questions"}` + `uretim_bilgisi.json` |
| Koşul adı | `sft_<run_adi>_cp<n>` (eski: `sft_main_cp<n>`); `base` bir kez üretildi, yeniden üretilmez |

---

## 2. Teacher verisi (v17)

- **Kaynak:** Open Images V7 **train** (val/test bölümlerine dokunulmaz). Sabit aday havuzu (seed 42, 30 000).
- **Validasyon:** `gemini-3.1-flash-lite`, Batch API; JSON `{valid, contains_living_thing, reason}`.
- **Teacher:** `gemini-3.8-flash`, sıcaklık 0.8, Batch API; JSON `{questions: [3]}`.
- **Kapı:** `gate_modu='kalibrasyon'` → eşik yok, soru filtresi yok (`GATE_ESIKLERI.surum = v0_kalibre_edilmedi`). MPNet + CLIP metrikleri satıra yazılır.
- **Prompt sürümü:** `prompt_surumu` etiketi iki prompt'ta da `judge_aligned_curiosity_v1_noleak` kaldı; ayırt etmek için `prompts.json` sha'sına bak (`e213…` eski, `df486ac4…` güncel).

| Run | Prompt | Set | Not |
|---|---|---|---|
| `teacher_openimages_batch_v1` | eski (`e213…`) | 1239 | `split_v1`'in kaynağı; sft_main_tek_kosu bundan |
| `prompt_denemesi2` | güncel (`df486ac4…`) | 613 | Havuz aynı olduğu için kısmen eski görseller; sft_main bölmesi test/val'i otomatik dışlar |

---

## 3. Bölme

- `split_v1` (teacher_openimages_batch_v1'den; `sorted(ids)` + `Random(42).shuffle`): test 100 / val 50 / train 1089. **Sadece okunur.**
- `sft_main` her run için bölmeyi kendisi türetir ve `sft/runs/<koşu>/bolme/`'ye yazar:
  - **test** = `split_v1` test (her zaman, her run'da aynı 100 görsel).
  - **train** = run'daki görseller − test − `split_v1` val. Sıra: önce `split_v1` train sırası, sonra `sha256(f"42:{image_id}")` sırası. Böylece eski run'da `train_250/500/1000` birebir eskisi gibi çıkar; yeni bir run'da (ör. VQG) bütün görseller hash sırasıyla dizilir.
  - **val** = `split_v1` val ∩ run. 50'den azsa eksik kısım **train'in sonundan** alınır (train'in başı bozulmaz). VQG için ayrı notebook (`merakli_model_sft_vqgtr`) val'i VQG'nin kendi val bölümünden alır (§8).
  - Kontroller: test ↔ train/val çakışması yok, val ↔ train çakışması yok, her listedeki görsel dosyası var.

---

## 4. SFT (`merakli_model_sft_main`)

### 4.1 Ayarlar (`AYAR`)

| Ayar | Değer | Not |
|---|---|---|
| `run_adi` | `teacher_openimages_batch_v1` · `prompt_denemesi2` · `vqg_tr_v1` | Değişen tek veri ayarı |
| `checkpointler` | ör. `[250, 500, 1000]` | Efektif batch'e tam bölünmeli |
| `epoch` | **1** | ⚠ Notebook'ta şu an `2` duruyor (12 Kasım sonrası değişmiş); tamamlanan koşuların hepsi 1 geçiş. Checkpoint'ler ilk geçişte alındığı için cp değerleri etkilenmez ama eğitim gereksiz uzar. |
| LoRA | r 16, α 32, dropout 0.05, `bias='none'`, hedef `.*language_model.*\.(q|k|v|o|gate|up|down)_proj$` | Görsel kodlayıcı + projektör donuk; assert ile kontrol |
| Optimizasyon | lr 1e-4, `constant_with_warmup`, 5 adım ısınma, batch 2 × birikim 5 = **efektif 10** | 250/500/1000 örnek = 25/50/100. adım |
| `max_uzunluk` | 1024 token | Aşılırsa collator hata verir |
| `max_steps` | `epoch × len(train) // 10` | |
| Val / checkpoint aralığı | checkpoint adımlarının EBOB'u (ör. 25) | Her aralıkta val loss + tam checkpoint |
| Değerlendirme batch | 2 | |

### 4.2 Determinizm

- `torch`'tan önce: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, `PYTHONHASHSEED=42`.
- `seed_everything(42)`: Python/NumPy/Torch/transformers seed, cuDNN deterministik + benchmark kapalı, **TF32 kapalı**, SDPA yalnızca `math`, `torch.use_deterministic_algorithms(True)`.
- Seed üç yerde yeniden atılır: ayarlardan sonra, **LoRA'dan hemen önce** (LoRA A başlatması aynı olsun), eğitimden önce.
- `TrainingArguments(full_determinism=True, seed=42, data_seed=42, dataloader_num_workers=0)`. `full_determinism` CUBLAS değerini `:16:8` yapıyor; `run_info`'da ikisi de kayıtlı.
- **Gradyan determinizm testi:** aynı batch'te gradyan iki kez hesaplanır, LoRA-B tensörleri bit düzeyinde karşılaştırılır; sonuç `run_info.determinizm.gradyan_testi_gecti`.
- Bit düzeyinde aynılık **aynı GPU türü + aynı sürümler** için geçerli. Tamamlanan koşular: **L4**, transformers 5.22.2, peft 0.21.2, torch 2.14.1+cu130. Kurulum hücresi sürüm sabitlemiyor (`transformers>=4.50`); yeni bir koşu öncekilerle bit düzeyinde aynı davranmalıysa bu sürümler sabitlenmeli.

### 4.3 Veri ve collator

- `sft_ornegi`: kullanıcı = `{image}` + kısa yönerge; asistan = `hedef_metin(questions)` (`q.strip()`, numaralı satırlar). Eğitim dosyası en büyük checkpoint'in listesi sırasıyla yazılır (`sft/runs/<koşu>/veri/train_<N>.jsonl`, `val.jsonl`; sha256 `run_info`'da).
- Görsel: `Image.open(image_path).convert('RGB')`; ek işlem yok (işleme `prepare()`'de yapıldı).
- Metin: `processor.apply_chat_template(messages, tokenize=False)` → `processor(text, images, padding=True)` (tokenizer varsayılan ayarlarıyla), sağ padding.
- **Maske:** etiketler, dizideki **son** `<start_of_turn>model\n` dizisinin sonuna kadar `-100`; padding `-100`. Loss yalnızca `1. … 2. … 3. …<end_of_turn>` üzerinde. Notebook eğitimden önce loss alınan kısmı ve tam girdiyi yazdırır; gözle kontrol edilir.
- Örnekler **karıştırılmaz** (`SequentialSampler`): cp_N tam olarak ilk N örneği görmüş olur.

### 4.4 Çıktılar

```
sft/runs/<koşu>/                       # koşu = sft_<run_adi>_<cp listesi>_s42  (ilk koşu: sft_main_tek_kosu_s42)
  bolme/{split.json, test.txt, val.txt, train_<n>.txt, train_tum.txt}
  veri/{train_<N>.jsonl, val.jsonl}
  checkpoints/checkpoint-<adım>/       # tam Trainer checkpoint'leri
  cp_<n>/adapter_*                     # checkpoint'lerden kopyalanan adaptörler
  processor/
  run_info.json                        # ayar, veri sha, bölme, prompt sha, val/eğitim loss, en düşük val cp, süre, GPU, determinizm, sürümler
```

En düşük val loss'lu checkpoint işaretlenir, ama ölçek karşılaştırması için **bütün** checkpoint'lerin test çıktısı üretilir. Val loss yalnızca o run'ın kendi val setindeki taklidi ölçer; **farklı run'ların val loss'ları karşılaştırılamaz** (val setleri farklı).

### 4.5 Test üretimi (sft_main §8)

Eğitimden sonra aynı oturumda: optimizer/scheduler bırakılır, gradient checkpointing kapatılır, bellek boşaltılır; her `cp_<n>` `load_adapter` + `set_adapter` ile yüklenir; `uret()` §1'deki ayarlarla `eval/sft_<run_adi>_cp<n>/` yazar. Eski koşul klasörlerine (`base`, `sft_main_*`) yazmayı assert engeller. Bellek yetmezse aynı `uret()` ayrı bir oturumda çalıştırılabilir (`sft_runs_evalutaion` örneği: aynı determinizm ayarları, `processor/` klasörden yüklenir).

### 4.6 Tamamlanan koşular

| Koşu | Veri | Checkpoint (val loss) | GPU / süre |
|---|---|---|---|
| `sft_main_tek_kosu_s42` | teacher_openimages_batch_v1, train_1000 | cp250 1.752 · cp500 1.645 · cp1000 **1.564** | L4 · 88 dk |
| `sft_prompt_denemesi2_250-500_s42` | prompt_denemesi2, train_500 | cp250 1.777 · cp500 **1.678** | L4 · 47 dk |
| `sft_vqg_tr_250-500-1000_s42` | HF vqg-tr → runs/vqg_tr (`merakli_model_sft_vqgtr`) | — | Henüz koşulmadı (25 Kasım) |

---

## 5. Değerlendirme (`merakli_model_degerlendirme_v2`)

**Ayar:** `rapor` (çıktı klasörü `eval/<rapor>/`, her karşılaştırmaya yeni ad), `modeller` (teacher otomatik eklenir), `judge_calistir`. Sabitler: `run_adi=teacher_openimages_batch_v1`, `bolme=split_v1`, `judge_surumu=judge_v1`, `judge_model=gemini-3.8-flash`, sıcaklık varsayılan, 8192 token.

**Korumalar:** rapor klasörü eski notebook'tan ya da başka koşul listesinden kalmaysa durur. Judge prompt'u önbellektekinden farklıysa durur. Bir koşulun `outputs.jsonl`'i puanlandıktan sonra değiştiyse durur (koşula yeni ad ver).

| Adım | Ne yapar |
|---|---|
| 1 Veri, temizlik, biçim | Bütün koşullara aynı temizlik: `**`, `__`, `` ` `` ve parantez içleri atılır, soru ilk `?`'te kesilir. Biçim tablosu: 3 soru, giriş metni, temizlikle değişen soru, `?` ile biten, birebir tekrarlı set, ort. kelime. Metrikler ve judge **temiz** sorularla çalışır (`temiz_sorular.jsonl`). |
| 2 chrF++ | sacrebleu `CHRF(word_order=2)`, her soru teacher'ın aynı görseldeki 3 sorusuna karşı (çoklu referans). **Şans tabanı:** aynı soru, test listesinde 37 sonraki görselin teacher sorularına karşı. Okunan değer `chrF++ − şans`. |
| 3 MPNet | `paraphrase-multilingual-mpnet-base-v2`; set içi ikili kosinüs → `semantic_intra_mean`, `semantic_intra_max` |
| 3 CLIP | Görsel `clip-ViT-B-32`, metin `clip-ViT-B-32-multilingual-v1`; her soru 100 test görseli arasında sıralanır → `visual_correct_image_similarity`, `visual_grounding_margin`, R@1, R@5, MRR (şans R@1 %1) |
| 4 Judge | judge_v1 (§7), batch, ortak önbellek `eval/judge_v1/sonuclar.jsonl`; yalnızca puanlanmamış (koşul, görsel) çiftleri gönderilir; istek sırası karıştırılır; şema hatası olan istek en fazla 3 kez yeniden gönderilir |
| 5 Özet | Her ölçütün dağılımı (% soru, tablo + yığılmış çubuk), ortalamalar **görsel düzeyinde bootstrap** (B = 5000, seed 42) %95 GA, teacher'la **eşli** fark; `ozet.md` |
| 6 Soru galerisi | `soru_galerisi.html` + koşul başına sayfa (görseller gömülü, judge puanlarıyla) |

**Metrik–judge ilişkisi (Spearman, havuz ve koşul içi):** yalnızca `degerlendirme_v1`'de var (rapor_v1 → `metrik_judge_iliskisi.csv`); v2'ye taşınmadı. Sonuç: otomatik metrikler judge'ı izlemiyor (bkz. bulgular 0000). Kalite iddiası judge'a dayanır; chrF++, R@k, MPNet tamamlayıcıdır.

**Kullanılmayan metrikler (karar verildi):** BLEU (eklemeli dilde zayıf, aynı görseli ayıramıyor), METEOR (İngilizce kaynaklara bağlı), ΔBLEU (puanlı referans yok), `semantic_diversity` (= 1 − intra_mean), Self-BLEU/Self-chrF, galeri tabanlı `grounding_*` (R@k ile çakışıyor), `mpnet_teacher_max` (chrF++ ile çakışıyor). Gerekçeler: bulgular 0b ve 3, `degerlendirme_v1_plani.md` §3.

**Raporlar:**

| Rapor | Koşullar | Notebook / judge | Durum (Drive, 25 Kasım) |
|---|---|---|---|
| `rapor_v1` | teacher, base, sft_main_cp250/500/1000 | degerlendirme_v1 / judge_v1 | Var (11 Kasım) |
| `rapor_v2` | teacher, base, sft_main_cp250/500, sft_prompt_denemesi2_cp250/500 | degerlendirme_v1 | Klasör 12 Kasım'da açıldı; notebook 18 Kasım'da judge_v2'ye çevrildi (`eval/judge_v2/` 18 Kasım). Hangi judge'la son yazıldığı `ozet.md`'deki sha'dan kontrol edilmeli |
| `rapor_v3` | base, sft_main_cp250/500, sft_prompt_denemesi2_cp250/500 | degerlendirme_v2 / judge_v1 | Ayarlı ama klasör yok: henüz çalıştırılmadı |

---

## 6. Judge ölçütleri (ortak şema)

Girdi: görsel (896 px JPEG) + setin 3 temiz sorusu; koşul adı gösterilmez. Prompt: v17'deki merak tanımı + 5 ölçüt. Çıktı yalnızca JSON (`response_schema` ile sabit), **gerekçe yok**.

| Ölçüt | Aralık | Kısaca |
|---|---|---|
| `gecersiz_onkabul` | 0–2 | 0 öncüller görselde · 1 makul çıkarım · 2 dayanaksız öncül ya da "…mi, yoksa …mi?" (düşük iyi) |
| `bosluk_derinligi` | 0–2 | 0 cevap görselde · 1 kısa yorum/tahmin ya da yalnız kadraj dışı yer · 2 neden/amaç/öncesi-sonrası/ilişki/duygu |
| `anlam_katkisi` | 0–2 | 0 ad/marka/tarih, kalıp, teknik · 1 küçük · 2 belirgin katkı |
| `merak_uyandirma` | 1–3 | Bakan biri cevabı ne kadar öğrenmek ister |
| `genel_puan` | 1–5 | Bütün tanım, doğallık ve kısalık (≤ 15 kelime) dahil |

## 7. Judge sürümleri

| Sürüm | Prompt sha | Fark | Nerede |
|---|---|---|---|
| **judge_v1** | `304fca68…` | Tanımda "MERAK SORUSU" başlığı ve "Doğal ve kısadır" maddesi var; ölçüt tanımları kısa | rapor_v1 (11 Kasım sonuçları), `degerlendirme_v2`; önbellek `eval/judge_v1/` |
| **judge_v2** | `0e6951cd…` | `gecersiz_onkabul` **bağlam temelli**: önce fotoğraftan makul okunabilecek bağlam kurulur, öncüller ona göre değerlendirilir (1 = "çoğu kişinin kuracağı makul okuma"; 2'ye "görülmeyen yoğunluğu veri kabul etme", "yanlış tanınmış nesne" eklendi). Diğer ölçütlerin açıklamaları genişletildi; tanımdan "MERAK SORUSU" başlığı ve "Doğal ve kısadır" maddesi çıktı; çıktı talimatı örnek yapıyla | `degerlendirme_v1`'in 18 Kasım hali (`eval/judge_v2/`), `judge_v2_vqg_insan` |

⚠ İki sürümün puanları **karşılaştırılamaz**. Koşullar arası karşılaştırmalar şimdiye kadar judge_v1 ile yapıldı. `degerlendirme_v1` notebook'u artık judge_v2'yi içeriyor; rapor_v1'i yeniden üretmek için judge_v1 prompt'u `degerlendirme_v2`'den alınmalı. Hangi sürümün ana judge olacağı açık karar (§11).

Sıcaklık: modelin varsayılanı (Gemini 3 için Google 1.0'ın altını önermiyor). Tutarlılık tekrar ile ölçüldü: judge_v1'de 87 soruda iki tekrar aynı puan %84–93.

---

## 8. VQG-tr zinciri (insan soruları)

| Adım | Notebook | Ne yapar | Çıktı |
|---|---|---|---|
| 1 | `vqg_olu_link_eleme_v7` | VQG CSV'lerindeki her `image_url`'i indirir; ölü, erişimsiz, görsel olmayan, yer tutucu, kenarı < 50 px ve geçici hatalı linkleri eler (geçiciler 2. turda yeniden denenir). Kalan satırlar orijinal CSV metniyle birebir yazılır | `vqg/canli/{bing,coco,flickr}_{train,val,test}_all.csv`, `images/` (orijinal baytlar), `link_durum.csv`, `rapor.json` |
| 2 | `vqg_ceviri_v1` | Soruları **görselsiz** Türkçeye çevirir: `gemini-3.1-flash-lite`, varsayılan sıcaklık, birebir aynı sorular bir kez çevrilir, 40'lık numaralı paketler; 100 soruluk pilot → batch → boş/`?`'siz/İngilizce kalan çevirilerin tamiri | `ceviri/vqg/*.csv` (+ `questions_tr`, `---` ayraçlı), `sozluk.jsonl` |
| 3 | `vqg_tr_hf_yukle_v1` | Görselli veri setini HF'ye yükler (train 3457 / validation 1726 / test 1716). AVIF/MPO gibi biçimler JPEG'e çevrilir | `scubukov/vqg-tr` (+ `json/`). **Paylaşım içindir; eğitim buradan okumaz** |
| 4 | `vqg_sft_veri_hazirla_v3` | sft_main'in okuduğu run klasörünü yazar (aşağıda) | `runs/vqg_tr_v1/{dataset.jsonl, images/, hazirlik_bilgisi.json}` |
| 5 | `merakli_model_sft_main` | `AYAR['run_adi'] = 'vqg_tr_v1'`, `checkpointler = [250, 500, 1000]`; başka hiçbir ayar değişmez | `eval/sft_vqg_tr_v1_cp<n>/` |

**`vqg_sft_veri_hazirla_v3` ayrıntıları:**
- Görseller: VQG **train + val** dosyaları (aynı image_id ikinci kez geçerse atlanır). **VQG test hariç:** insan puanlı sorular orada; judge–insan karşılaştırması ve ileride VQG üzerinde değerlendirme için ayrılmış.
- Tekrar eleme anahtarı: küçük harf (Türkçe İ/ı dahil), noktalama yok, baştaki "o/bu/şu/bunlar/şunlar/onlar" atılır ("Fil kaç yaşında?" = "O fil kaç yaşında?"). İlk geçen kalır.
- 3 soru: `random.Random(f"42:{image_id}").sample(tekil, 3)`, orijinal sırayla. 3'ten az farklı sorusu olan görsel atlanır. Çevirisi eksik satır atlanır.
- Görseller orijinal dosyadan (`vqg/canli/images/`) **v17 `prepare()` ile birebir aynı kodla** hazırlanır; işlem imzası `images/_islem_surumu.txt`'de tutulur (değişirse görseller yeniden üretilir); 20 rastgele görselde bayt bayt aynılık kontrol edilir.
- `dataset.jsonl` satırı: `image_id`, `questions`, `image_file`, `source` (`vqg_bing/coco/flickr`), `vqg_split`, `questions_en`, `secilen_sira`, `soru_sayisi_orijinal`, `soru_sayisi_tekil`. Teacher test/val ile çakışma kontrol edilir.
- Bu run sft_main ile eğitilirse val, train sırasının son 50 görseli olur (VQG train + val havuzlanmış olduğu için).
- `ratings` yalnızca VQG test'te var (orijinal VQG'de yalnız test puanlanmış); HF'de train/validation'da boş liste beklenen durum. Testte soru sayısıyla puan sayısı uyuşmayan satırlarda `ratings` boş bırakılır (`vqg_tr_hf_yukle_v1`: `puan_sayisi_uyusmuyor_bos_birakildi`).

**VQG SFT için kullanılan notebook: `merakli_model_sft_vqgtr.ipynb`** (24–25 Kasım; 4 → 5 yolunun yerine, kullanıcı kararı)
- `merakli_model_sft_main`'in kopyası: kurulum/determinizm, SFT verisi, model+LoRA, collator+maske, determinizm testi, eğitim, checkpoint ve test üretimi hücreleri **karakter karakter aynı**. Sürümler önceki koşulara sabitlenir (transformers 5.22.2, peft 0.21.2; torch kontrol edilip uyarılır). `epoch: 1`, checkpoint 250/500/1000, L4.
- **Veri HF'den** (`scubukov/vqg-tr`, train + validation parquet'leri): normalize-tekrarlar (küçük harf, `?.!,` ve boşluk) atılır, `Random(f"42-{image_id}")` ile 3 soru seçilir (orijinal sırayla); <3 farklı soru olan görsel atılır.
- Sıra `sha256(f"42:{image_id}")`. **Train:** HF `train`'in ilk 1000'i. **Val:** HF `validation`'ın ilk 50'si (VQG'nin kendi val'i; train'le çakışmaz).
- Görseller v17 `prepare()` ile aynı işlem (exif_transpose, RGB, `thumbnail(896)`, JPEG q88) → `runs/vqg_tr/images/`; `runs/vqg_tr/dataset.jsonl` teacher biçiminde (+ `kaynak`, `questions_tum`, `split`). Koşu `sft/runs/sft_vqg_tr_250-500-1000_s42/`, test çıktısı `eval/sft_vqg_tr_cp<n>/`.
- `vqg_sft_veri_hazirla_v3` yolundan farkları: kaynak HF (AVIF/MPO görseller yüklemede JPEG q95'e çevrilmişti; bunlarda EXIF yönü kaybolmuş olabilir), tekrar anahtarı daha basit ("o/bu/şu" atılmıyor), val ayrı bölümden.

**Yorum uyarısı:** VQG koşusunda yalnızca soru kaynağı değil, eğitim görsellerinin dağılımı da değişir (Bing olay görselleri, COCO, Flickr ↔ Open Images). Test yine Open Images'tadır.

---

## 9. Judge–insan karşılaştırması (`vqg_judge_insan_karsilastirma_v1`)

- **Amaç:** judge, insanların iyi bulduğu soruları da iyi buluyor mu?
- **Kurulum:** VQG test; 20 görsel × 3 soru = 60 soru, insan çoğunluk puanı (1–3) başına ~20 soru. Görseller `prepare()` ile bellekte. Judge **judge_v2** (sha `0e6951cd…` assert ile), her görsel 2 tekrar (40 çağrı). Ölçekler farklı olduğu için **sıralama** (Spearman) karşılaştırılır. Çıktı `eval/judge_v2_vqg_insan/`.
- **Sonuç (24 Kasım):**

| İnsan puanı | önkabul | derinlik | katkı | merak | genel |
|---|---|---|---|---|---|
| 1 | 0.68 | 0.95 | 0.42 | 1.20 | 1.50 |
| 2 | 0.75 | 1.27 | 0.42 | 1.38 | 1.68 |
| 3 | 0.52 | 1.45 | 0.72 | 1.55 | 2.12 |

Spearman (insan × judge, %95 GA): derinlik **0.31 [0.08, 0.52]**; genel 0.17 [−0.16, 0.47]; merak 0.21 [−0.09, 0.47]; katkı 0.14 [−0.17, 0.43]; önkabul −0.08 [−0.37, 0.20]. Ortalamalar insan puanıyla aynı yönde artıyor, ama 60 soruda yalnızca derinlik ilişkisi sıfırdan ayrılıyor. VQG'nin 2016 kalite ölçeği bizim merak tanımımızla aynı şeyi ölçmüyor; bu sonuç judge'ın geçerliliği için zayıf ama tutarlı bir destek.

---

## 10. Klasör yapısı (Drive `merakli_model/`)

```
runs/<run>/                 dataset.jsonl, images/, prompts.json (teacher) | hazirlik_bilgisi.json (VQG)
splits/split_v1/            split.json (+ txt listeleri)
sft/runs/<koşu>/            bkz. §4.4
eval/base/, eval/sft_*/     outputs.jsonl, uretim_bilgisi.json
eval/judge_v1/              prompt.json, kalibrasyon.*, sonuclar.jsonl (ortak önbellek), batch_jobs.jsonl, hatalar.jsonl, batch/
eval/judge_v2/              (degerlendirme_v1'in 18 Kasım hali)
eval/rapor_v1|v2|v3/        bicim.csv, chrf.csv, set_metrikleri.csv, set_ve_gorsel.csv, soru_metrikleri.csv,
                            dagilim_<ölçüt>.csv, judge_dagilimlari.png, judge_ortalamalar.csv, ozet.md, soru_galerisi*.html
eval/judge_v2_vqg_insan/    sonuclar.jsonl, tablo1_insan_puanina_gore.csv, tablo2_spearman.csv, soru_bazinda.csv
vqg/raw/, vqg/canli/        VQG CSV'leri; canli = ölü linkler elenmiş + images/
ceviri/vqg/                 Türkçe çevirili CSV'ler
```

---

## 11. Açık noktalar ve bilinen sorunlar

1. **Ana judge sürümü:** judge_v1 mi judge_v2 mi? Seçilene göre bütün koşullar aynı sürümle puanlanmalı (judge_v2 seçilirse rapor_v1/v3 koşullarının yeniden puanlanması gerekir).
2. `sft_main`'deki `epoch: 2` → 1'e geri alınmalı (ya da bilinçli bir karar olarak kaydedilmeli).
3. `sft_main` kurulumu sürüm sabitlemiyor; bit düzeyinde tekrar için transformers 5.22.2 / peft 0.21.2 sabitlenmeli.
4. Metrik–judge ilişkisi bölümü `degerlendirme_v2`'de yok; yeni koşullar için gerekirse eklenmeli.
5. Teacher verisinin büyük kısmı eski prompt'la; judge yeni tanımla puanlıyor (teacher'ın düşük çıkması bulgu, hata değil).
6. Judge teacher'la aynı aile (Gemini): teacher sorularını kayırma riski. Gerekçe kaydedilmediği için tutarsız puanların nedeni sonradan görülemez.
7. SFT-judge-filtreli koşu (teacher verisinin önkabul ölçütüyle filtrelenmesi) planlı ama yapılmadı.
