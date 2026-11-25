#!/usr/bin/env python3
"""
VQG'deki Flickr (ve Wikimedia) görsellerini KENDİ BİLGİSAYARINDAN indirir.
Colab'ın IP'si Flickr tarafından engellendiği için bu adım lokalde yapılır.

Kullanım (VQG CSV'lerinin olduğu klasörde):
    pip install requests pillow tqdm
    python3 flickr_lokal_indir.py --csv-klasoru ~/İndirilenler/Visual_Question_Generation_dataset_1.0 --cikti ~/vqg_flickr

Çıktılar (--cikti altında):
    images/<image_id>.<uzantı>   inen görseller (orijinal baytlar, dönüştürme yok)
    flickr_sonuc.jsonl           her linkin sonucu; Colab notebook'unun ara kaydıyla AYNI formatta

Güvenlik önlemleri:
    - İstekler sırayla ve aralıklı gider (varsayılan: 1 istek / 0.7 sn).
    - 429 gelirse 60 sn bekler; art arda --sigorta kadar 429 gelirse DURUR
      (IP'n de engellenmeye başladıysa daha fazla zorlamaz).
    - Kaldığı yerden devam eder: inmiş görseller ve sonuçlanmış linkler atlanır.
"""
import argparse, csv, hashlib, io, json, sys, time
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **k): return x

Image.MAX_IMAGE_PIXELS = None
TARAYICI_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
WIKI_UA = "vqg-link-check/1.0 (research dataset cleanup) python-requests"
YER_TUTUCU_KELIMELER = ("unavailable", "removed", "not_found", "notfound", "no_image",
                        "noimage", "placeholder", "deleted", "default_image", "image_not")
UZANTI = {"JPEG": "jpg", "MPO": "jpg", "PNG": "png", "GIF": "gif", "WEBP": "webp",
          "AVIF": "avif", "BMP": "bmp", "TIFF": "tif"}
CSV_ADLARI = [f"{k}_{s}_all.csv" for k in ("bing", "coco", "flickr") for s in ("train", "val", "test")]


def hedef_mi(url, wiki):
    h = urlparse(url).netloc.lower()
    if "staticflickr.com" in h or h.endswith("flickr.com"):
        return True
    return wiki and ("wikimedia.org" in h or "wikipedia.org" in h)


def gorsel_bilgisi(veri):
    with Image.open(io.BytesIO(veri)) as im:
        im.verify()
    with Image.open(io.BytesIO(veri)) as im:
        im.load()
        return im.size, im.format


def mevcut_dosya(img_dir, iid):
    for p in img_dir.glob(f"{iid}.*"):
        if not p.name.endswith(".part"):
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-klasoru", required=True, help="9 VQG CSV'sinin olduğu klasör")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--aralik", type=float, default=0.7, help="İstekler arası en az saniye")
    ap.add_argument("--sigorta", type=int, default=10, help="Art arda bu kadar 429 gelirse dur")
    ap.add_argument("--wiki-haric", action="store_true", help="Wikimedia linklerini alma")
    ap.add_argument("--min-kenar", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0, help="Deneme için ilk N link")
    a = ap.parse_args()

    out = Path(a.cikti).expanduser(); img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    kayit = out / "flickr_sonuc.jsonl"

    # Linkleri CSV'lerden topla (url -> image_id)
    link_id = {}
    for ad in CSV_ADLARI:
        p = Path(a.csv_klasoru).expanduser() / ad
        if not p.exists():
            print(f"UYARI: {p} yok, atlanıyor"); continue
        with open(p, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if hedef_mi(row["image_url"], not a.wiki_haric):
                    link_id.setdefault(row["image_url"], row["image_id"])
    linkler = list(link_id)[: a.limit or None]

    # Kaldığı yerden devam: kesin sonuçlu linkleri atla
    bitti = {}
    if kayit.exists():
        for satir in open(kayit, encoding="utf-8"):
            try:
                r = json.loads(satir); bitti[r["url"]] = r
            except json.JSONDecodeError:
                pass
    kalan = [u for u in linkler if bitti.get(u, {}).get("durum") in (None, "gecici_hata")
             or (bitti[u]["durum"] == "ok" and mevcut_dosya(img_dir, link_id[u]) is None)]
    print(f"\nHedef link: {len(linkler)} | daha önce biten: {len(linkler) - len(kalan)} | denenecek: {len(kalan)}")

    sayac = {"i": 0, "ok": 0}
    def yaz(r, sure):
        sayac["i"] += 1
        sayac["ok"] += r["durum"] == "ok"
        boyut = ""
        if r["durum"] == "ok":
            boyut = f"{(img_dir / r['dosya']).stat().st_size / 1e6:5.1f} MB {r['w']}x{r['h']}"
        print(f"[{sayac['i']}/{len(kalan)}] {r['durum']:12} {str(r['http']):4} {boyut:24} "
              f"{sure:5.1f} sn  {r['url'].rsplit('/', 1)[-1][:40]}", flush=True)

    print(f"Çıktı klasörü: {out}\nİlerleme anında kaydediliyor: {kayit}\n"
          "Ctrl+C ile durdurabilirsin; aynı komutla kaldığı yerden devam eder.\n", flush=True)
    s = requests.Session()
    ard_arda_429, son_istek, toplam_mb = 0, 0.0, 0.0
    with open(kayit, "a", encoding="utf-8") as f:
        for u in kalan:
            iid = link_id[u]
            r_kayit = dict(url=u, kaynak=u, durum="olu", http=None, neden="", son_url="",
                           w=None, h=None, bicim=None, sha=None, dosya="")
            bekle = son_istek + a.aralik - time.monotonic()
            if bekle > 0:
                time.sleep(bekle)
            son_istek = time.monotonic()
            ua = WIKI_UA if "wiki" in urlparse(u).netloc else TARAYICI_UA
            try:
                r = s.get(u, headers={"User-Agent": ua}, timeout=(10, 60), allow_redirects=True)
            except requests.RequestException as e:
                r_kayit.update(durum="gecici_hata", neden=type(e).__name__)
                f.write(json.dumps(r_kayit, ensure_ascii=False) + "\n"); f.flush()
                yaz(r_kayit, time.monotonic() - son_istek)
                continue

            r_kayit.update(http=r.status_code, son_url=r.url)
            if r.status_code == 429:
                ard_arda_429 += 1
                r_kayit.update(durum="gecici_hata", neden="sunucu")
                f.write(json.dumps(r_kayit, ensure_ascii=False) + "\n"); f.flush()
                yaz(r_kayit, time.monotonic() - son_istek)
                if ard_arda_429 >= a.sigorta:
                    print(f"\nDURDU: art arda {ard_arda_429} kez 429. Bu IP de kısıtlanıyor olabilir. "
                          "Birkaç saat sonra --aralik değerini büyütüp (ör. 2) tekrar çalıştır; kaldığı yerden devam eder.")
                    break
                print(f"   429 alındı ({ard_arda_429}/{a.sigorta}); 60 sn bekleniyor...", flush=True)
                time.sleep(60)
                continue
            ard_arda_429 = 0

            if r.status_code == 200:
                if r.url != u and any(k in r.url.lower() for k in YER_TUTUCU_KELIMELER):
                    r_kayit.update(durum="yer_tutucu", neden="yonlendirme_adresi")
                else:
                    try:
                        (w, h), bicim = gorsel_bilgisi(r.content)
                        if min(w, h) < a.min_kenar:
                            r_kayit.update(durum="cok_kucuk", w=w, h=h, bicim=bicim)
                        else:
                            dosya = f"{iid}.{UZANTI.get(bicim, 'img')}"
                            tmp = img_dir / (dosya + ".part")
                            tmp.write_bytes(r.content); tmp.rename(img_dir / dosya)
                            toplam_mb += len(r.content) / 1e6
                            r_kayit.update(durum="ok", w=w, h=h, bicim=bicim, dosya=dosya,
                                           sha=hashlib.sha256(r.content).hexdigest())
                    except Exception:
                        r_kayit.update(durum="gorsel_degil", neden=r.headers.get("Content-Type", "")[:60])
            elif r.status_code >= 500:
                r_kayit.update(durum="gecici_hata", neden="sunucu")
            else:
                r_kayit.update(durum="erisim_yok" if r.status_code in (401, 403) else "olu", neden="http")
            f.write(json.dumps(r_kayit, ensure_ascii=False) + "\n"); f.flush()
            yaz(r_kayit, time.monotonic() - son_istek)

    son = {}
    for satir in open(kayit, encoding="utf-8"):
        try:
            r = json.loads(satir); son[r["url"]] = r
        except json.JSONDecodeError:
            pass
    from collections import Counter
    print("\nSonuç:", dict(Counter(son[u]["durum"] for u in linkler if u in son)))
    print(f"Bu çalıştırmada inen: {toplam_mb:.0f} MB | images klasörü: "
          f"{sum(p.stat().st_size for p in img_dir.iterdir()) / 1e9:.2f} GB")


if __name__ == "__main__":
    sys.exit(main())
