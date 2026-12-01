# merakli_ortam_2026-12-01 · Meraklı Model sabit ortamı

Bu klasör, Meraklı Model'in bütün kodunun (eğitim, üretim/inference, değerlendirme, veri üretimi) çalıştığı Python ortamını **tam olarak** tanımlar ve her makinede aynı şekilde kurar. Colab'da da RunPod'da da aynı betik kullanılır; makinenin kendi Python'una ve paketlerine dokunulmaz, her şey ayrı bir venv'e kurulur.

**Kural:** Bu klasördeki dosyalar değiştirilmez. Yeni bir paket ya da sürüm gerekirse yeni tarihli bir klasör açılır (`merakli_ortam_<tarih>`). Böylece eski bir sonucun hangi ortamda üretildiği her zaman geri kurulabilir.

## Dosyalar

| dosya | içerik |
|---|---|
| `requirements_tam.txt` | Kullandığımız **206 paketin tamamı**, tam sürümüyle (`==`). Bölüm [A]: RunPod referans ortamının 178 pip paketi, değiştirilmeden. Bölüm [B]: sonradan eklenen 28 paket (değerlendirme + Gemini istemcisi), [A]'nın hiçbir sürümünü değiştirmeden çözüldü. |
| `python_surumu.txt` | `3.12.3` (RunPod'daki Python sürümü) |
| `uv_surumu.txt` | `0.11.32` (kurulum aracı) |
| `beklenen_freeze_sha256.txt` | Doğru kurulmuş bir ortamın paket listesinin sha256 özeti (aşağıda) |
| `kur_ortam.sh` | Kurar ve doğrular |
| `dogrula_venv.py` | Doğrular, kanıtları `--json` ile dosyaya yazar |

Önceki klasör `merakli_ortam_2026-11-30` ile **paket içeriği birebir aynı** (iki liste tek dosyada birleştirildi; beklenen özet aynı).

## Kullanım

```bash
# Colab (venv: /content/merakli_venv)
bash /content/drive/MyDrive/merakli_model/ortam/merakli_ortam_2026-12-01/kur_ortam.sh
/content/merakli_venv/bin/merakli-python betik.py

# RunPod (venv: /workspace/merakli_venv)
MERAKLI_VENV=/workspace/merakli_venv bash <klasör>/kur_ortam.sh
/workspace/merakli_venv/bin/merakli-python betik.py
```

Venv her zaman `merakli-python` ile çalıştırılır. Bu sarmalayıcı makinenin `LD_LIBRARY_PATH`'inden yalnızca GPU sürücüsünün klasörünü bırakır; böylece torch, makinedeki sistem CUDA/NCCL kütüphanelerini değil, venv'deki pip kütüphanelerini yükler.

## Kurulum ne yapıyor

1. `uv` sabit sürümüyle kurulur.
2. `python_surumu.txt`'deki Python (python-build-standalone) indirilir, venv açılır.
3. Paketler `--no-deps` ile kurulur: listede olmayan hiçbir paket kurulamaz, listedekiler yalnızca yazılı sürümüyle kurulur. Kaynak sabit: `torch` ve `torchvision` yalnızca `download.pytorch.org/whl/cu130`'dan, diğer her şey yalnızca PyPI'dan.
4. **Kurulum sırası sabit:** önce 14 `nvidia-*-cu12` paketi, sonra torch, sonra diğerleri. cu12 ve cu13 nvidia paketlerinin bazıları aynı klasöre aynı adlı dosya yazıyor (ör. `nvidia/cudnn/lib/libcudnn.so.9`). RunPod'da cu13 dosyaları üstteydi; aynı sıra bunu her seferinde aynı yapıyor. (Tek komutta kurulduğunda uv paralel kurduğu için hangisinin üstte kalacağı rastgeleydi: 1 Aralık'ta önce NCCL, sonra cuDNN hatası bu yüzden çıktı.)
5. Doğrulama (aşağıdaki 1. ve 2. kanıt). Tek bir fark varsa kurulum hata verir.

## Ortamların aynı olduğunu nasıl kanıtlarız

Üç seviye var. Her seviye bir öncekinden daha güçlü bir kanıt.

### 1. Paketler aynı: `freeze sha256`

`dogrula_venv.py`, kurulu ortamın bütün paketlerini (`uv pip freeze`, adlar normalize, alfabetik) listeler ve sha256 özetini alır. Doğru kurulmuş her ortamda bu özet:

```
49399c22b30869e621cdeaf848ae30ceb6fdfae26ca6904b8c990ba454e7c46f
```

Tek bir paketin tek bir sürümü farklıysa ya da fazladan/eksik paket varsa özet değişir ve doğrulama durur. Özet `ortam.json`'a yazılır; iki koşunun `ortam.json`'larındaki `freeze_sha256` aynıysa, ikisi de aynı paketlerle çalışmıştır.

### 2. torch'un çalışırken kullandığı kütüphaneler aynı

Paketin kurulu olması, çalışırken onun kullanıldığını göstermez (1 Aralık'ta Colab'da torch, venv'deki NCCL'i değil başka bir NCCL'i yükleyip çöktü). Doğrulama bu yüzden GPU varsa küçük bir matris çarpımı ve bir konvolüsyon çalıştırır, süreçte gerçekten yüklenen kütüphanelerin yollarını okur (`/proc/self/maps`) ve şunları kontrol eder:

- cuBLAS, cuBLASLt, cuDNN, NCCL, cudart, nvrtc, nvJitLink, cuSPARSE: **hepsi venv içinden** (yalnızca GPU sürücüsü `libcuda.so` dışarıdan),
- çalışma anındaki cuDNN sürümü = 9.24.0, NCCL sürümü = 2.30.7 (listedeki cu13 paketleri).

Yollar ve sürümler `ortam.json`'a yazılır.

### 3. Sayısal sonuç aynı: 5 adım testi (bit düzeyinde)

Asıl kanıt budur. `prompt_denemesi2` eğitiminin ilk 5 adımı, deterministik ayarlarla (`full_determinism`, `CUBLAS_WORKSPACE_CONFIG`, SDPA math, TF32 kapalı) çalıştırılır ve 5. adımın eğitim loss'u tam basamaklarıyla karşılaştırılır.

**Referans değer (RunPod L4, sürücü 595.112.07, 30 Kasım 2026): `3.0891170501708984`**

Bu değer RunPod'da iki farklı Python sürümüyle (3.12.3 ve 3.13.18) **bit düzeyinde aynı** çıktı. Yani Python sürümü ve derlemesi hesabı etkilemiyor; hesabı torch'un derlenmiş kütüphaneleri ve CUDA yapıyor, onlar da 1. ve 2. seviyede sabitlendi.

Yorumu:
- Aynı değer çıkarsa: o makinedeki ortam, eğitim için RunPod referansıyla bit düzeyinde aynı.
- Farklı çıkarsa: fark, bu klasörün kontrol edemediği katmandan geliyor (GPU sürücüsü, GPU modeli/donanımı, işletim sistemi). O makinede yapılan koşular referans koşularla bit düzeyinde karşılaştırılamaz; kendi aralarında karşılaştırılabilir.

## Durum (1 Aralık 2026)

| makine | 1. paketler | 2. kütüphaneler | 3. 5 adım testi |
|---|---|---|---|
| RunPod L4 (şablon Python'u, venv'siz; 30 Kasım) | — (venv yoktu; pod'un `pip freeze`'i referans listenin kaynağı) | ✓ (`ldd`: cuBLAS/cuDNN/NCCL pip'ten) | ✓ referans: `3.0891170501708984` |
| Colab, bu kurulum (1 Aralık) | ✓ | ✓ | henüz yapılmadı |
| RunPod, bu kurulum | henüz yapılmadı | henüz yapılmadı | henüz yapılmadı |

## Kontrol edilemeyenler (kaydedilir, seçilemez)

- **GPU sürücüsü:** makineyi veren sağlayıcıdan gelir. `ortam.json`'a sürücü sürümü ve güç limiti yazılır.
- **İşletim sistemi ve sistem kütüphaneleri:** Colab'da Colab'ın imajı (çalışma zamanı sürümü sabitlenebilir, ör. 2026.10), RunPod'da şablon imajı.
- **Fiziksel GPU:** model seçilebilir (L4), kartın kendisi seçilemez.

## Geçmiş

- 11–12 Kasım Colab koşularının ortamı kaydedilmemişti ve geri kurulamadı: aynı kod ve paketlerle RunPod'da 5. adım loss'u `3.0891170501708984`, Colab'da `3.084861183166504` (fark %0,14). Bu klasör bu yüzden var.
- Ayrıntı: proje notu `egitim_ortami_surumleri.md`.
