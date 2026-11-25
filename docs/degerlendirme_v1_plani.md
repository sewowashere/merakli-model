# Meraklı Model · Değerlendirme v1 planı

*11 Kasım 2026 (16:40 sürümü) · Notebook: `Colab Notebooks/merakli_model_degerlendirme_v1.ipynb`, dosya kimliği `1W-_JGRNC-SFPbSJFGaOmYMHRzfOW8xPB` (13:39 UTC). Aynı adlı ikinci bir dosya daha var (`1mRYj9abwKSa_CPlVlblLiYS4yAbwgPFB`, 13:32 UTC; paralel bir oturumdan, BLEU ana metrik ve sıcaklık 0 ile). Bu doküman 13:39 sürümünü anlatır. Bu doküman `sft_ve_degerlendirme_pipeline.md` Bölüm B'nin (eski 4 bayrak, BLEU, grounding_pct, geçme kuralı) yerini alır.*

## 1. Amaç

Küçük modelin (base, cp250/500/1000) 100 test görselinde merak tanımına göre **nasıl bir başarı dağılımı** gösterdiğini görmek, teacher'la yan yana. **Soru elenmez, geçme kuralı yok**; her ölçütün dağılımı raporlanır (kullanıcı kararı, 11 Kasım).

## 2. Koşullar ve veri

- Aynı 100 test görseli (`splits/split_v1/split.json` → `test`).
- `teacher` (dataset.jsonl, eski prompt sha `e213…`) · `base` · `sft_main_cp250` · `sft_main_cp500` · `sft_main_cp1000` (`eval/<koşul>/outputs.jsonl`, kısa yönerge, greedy, 256 token).
- **Temizlik (bütün koşullara aynı kural):** `**`, `` ` `` ve parantez içi açıklamalar atılır, soru ilk `?`'te kesilir. Base'de 300 sorunun 191'i değişiyor; SFT ve teacher'da 1–2 soru. Temiz sorular: `eval/rapor_v1/temiz_sorular.jsonl`.

## 3. Ölçümler (çakışmasız set, 11 Kasım kullanıcı kararı)

| Ne soruyor? | Ölçüm | Not |
|---|---|---|
| Biçim | 3 soru, giriş metni, `?`, birebir tekrar | |
| Teacher'a benzerlik | **chrF++** (teacher'ın 3 sorusu çoklu referans) + şans tabanı; okunacak değer `chrF++ − şans` | BLEU çıkarıldı: eklemeli dilde zayıf; bizim veride doğru görseli ayırma oranı cp1000'de chrF++ 0.80, BLEU 0.70 |
| Set içi benzerlik | **semantic_intra_mean**, **semantic_intra_max** (MPNet) | `semantic_diversity` = 1 − intra_mean olduğu için çıkarıldı; Self-BLEU/Self-chrF aynı şeyi sözcük düzeyinde ölçtüğü için çıkarıldı |
| Görsele aitlik | **visual_correct_image_similarity**, **visual_grounding_margin**, **R@1**, **R@5**, **MRR**, source_rank (CLIP; 100 test görseli arasında) | `select_models_evaluation_d1` notebook'undaki tanımların aynısı. Galeri tabanlı `grounding_*` R@k ile, `mpnet_teacher_max` chrF++ ile çakıştığı için çıkarıldı |
| Merak tanımına uygunluk | Judge: 5 ölçütün **dağılımı** (koşul × seviye, % soru; tablo + yığılmış çubuk grafik) ve ortalaması | |
| Metrik–judge ilişkisi (B7) | Her metrik × her judge ölçütü Spearman ρ; havuz ve koşul içi ortalama | |

Ortalamalar görsel düzeyinde bootstrap %95 GA (B=5000); teacher'la farklar eşli.

## 4. Judge (judge_v1)

**Prompt:** görev cümlesi → v17 üretim prompt'undaki **merak tanımı birebir** (MERAK + MERAK SORUSU) → 5 ölçüt, olumlu talimatla ve tanımın ilgili maddesine bağlanarak → çıktı: yalnızca JSON.
- Ayrı "temel kural" bölümü yok; görsel kanıt yönlendirmesi `gecersiz_onkabul` ölçütünün içinde ("öncülleri fotoğrafta görülen ve okunabilen şeylerle karşılaştır").
- Ölçütler prompt'ta numarasız; prompt'ta örnek puan değeri yok (çıpalama riski). Yapı `response_schema` ile sabitleniyor.
- **Çıktı yalnızca `soru_no` + 5 puan, gerekçe yok** (maliyet; gerekçeler okunmayacak).

| Ölçüt | Aralık | Tanımdaki madde | Seviyeler |
|---|---|---|---|
| `gecersiz_onkabul` | 0–2 | Varsayımda bulunmaz | 0 öncüller görselde/okunabilir · 1 makul çıkarım · 2 dayanaksız öncül ya da "…mi, yoksa …mi?". Düşük iyidir. |
| `bosluk_derinligi` | 0–2 | Görünenin ötesine gider | Özgün tanım: 0 cevap görselde · 1 kısa yorum/tahmin ya da yalnızca kadraj dışı yer · 2 görünmeyen bilgi (neden, amaç, öncesi/sonrası, ilişki, duygu) |
| `anlam_katkisi` | 0–2 | Sahneyi anlamaya katar | 0 ad/marka/tarih, kalıp ya da teknik · 1 küçük katkı · 2 belirgin katkı |
| `merak_uyandirma` | 1–3 | Görünenin ötesini arzulamak | Bakan biri cevabı ne kadar öğrenmek ister (yalnızca istek) |
| `genel_puan` | 1–5 | Bütün tanım | Doğallık ve kısalık dahil: 1 merak sorusu değil … 5 örnek merak sorusu |

**Sıcaklık (açık karar):**
- Paralel oturumun notu: judge bir ölçüm aracı, sıcaklık 0 olmalı; üretimdeki 0.8 çeşitli soru içindi, judge'da sadece gürültü ekler.
- Ancak Google, Gemini 3 ailesi için sıcaklığı varsayılan 1.0'ın altına indirmemeyi öneriyor (döngü ve kalite düşüşü riski). 13:39 sürümü bu yüzden **varsayılanı** kullanıyor (`judge_sicaklik=None`) ve gürültüyü kalibrasyonda her isteği **iki kez** sorarak ölçüyor. Tutarlılık düşük çıkarsa sıcaklık 0 denenip karşılaştırılabilir.

**Sıra:**
1. Kalibrasyon: 10 görsel × (teacher, base, cp1000) × 2 tekrar = 60 senkron çağrı. Bakılanlar: iki tekrarda aynı puan oranı, ölçütler arası Spearman, `kalibrasyon_oku()` ile görselle okuma.
2. Gerekirse prompt düzeltilir, `judge_surumu` artırılır.
3. Tam koşu: 5 koşul × 100 görsel = 500 istek, batch.

**Çıktılar:** `eval/judge_v1/{prompt.json, kalibrasyon.jsonl, kalibrasyon.csv, sonuclar.jsonl, hatalar.jsonl, batch_jobs.jsonl, batch/}` · `eval/rapor_v1/{ozet.md, bicim.csv, chrf.csv, set_metrikleri.csv, set_ve_gorsel.csv, soru_metrikleri.csv, dagilim_<ölçüt>.csv, judge_dagilimlari.png, judge_ortalamalar.csv, metrik_judge_iliskisi.csv}`.

## 5. İlk ölçümler (judge'sız, 11 Kasım)

| Koşul | Ort. kelime | chrF++ − şans [%95 GA] |
|---|---|---|
| base | 9.1 | 3.3 [2.4, 4.3] |
| cp250 | 9.6 | 5.5 [4.3, 6.8] |
| cp500 | 11.5 | 6.3 [5.2, 7.4] |
| cp1000 | 10.8 | 7.3 [5.9, 8.7] |

Teacher'a benzerlik görülen veri miktarıyla düzenli artıyor (teacher ort. 12.4 kelime). Sözcük düzeyinde SFT setleri teacher'dan daha tekrarlıydı (Self-chrF teacher 19.3, cp250 34.7, cp1000 30.4); MPNet `semantic_intra_*` ile doğrulanacak. MPNet, CLIP ve judge Colab'da çalıştırılacak.

## 6. Bilinen sınırlamalar

- Notebook'un Gemini yolları (senkron, batch, `response_schema`) gerçek API ile denenmedi; kalibrasyon ilk gerçek test. Şema reddedilirse `uretim_ayari()` içinden `response_schema` çıkarılabilir (kodda doğrulama zaten var).
- Judge teacher'la aynı aile: teacher sorularını kayırma riski.
- Teacher verisi eski prompt'la üretildi, judge yeni tanımla puanlıyor; teacher'ın düşük çıkması bir bulgu olur, hata değil.
- Gerekçe kaydedilmediği için tutarsız bir puanın nedenine sonradan bakılamaz; gerekirse o görseller tek tek yeniden sorulabilir.
- R@k ve görsel benzerlik, görünen ayrıntıyı tarif eden soruları ödüllendirebilir; judge ile birlikte okunmalı.
