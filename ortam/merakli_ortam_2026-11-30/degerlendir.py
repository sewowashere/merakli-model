# Meraklı Model · Değerlendirme (merakli_model_degerlendirme_v2 notebook'unun betik hali)
# Sabit ortamda (merakli_ortam_2026-11-30 venv'i) çalışır. Notebook'tan farkları yalnızca:
#   - pip kurulum hücresi yok (paketler sabit ortamdan gelir)
#   - AYAR'ın değişen kısmı MERAKLI_AYAR (JSON dosyası) ile verilir
#   - display() yazdırır; grafik ekrana değil yalnızca dosyaya kaydedilir
# Kullanım: MERAKLI_ROOT=… MERAKLI_AYAR=ayar.json GEMINI_API_KEY=… python degerlendir.py
import os, sys
import matplotlib
matplotlib.use('Agg')
import pandas as _pd
_pd.set_option('display.width', 250); _pd.set_option('display.max_columns', 60)
def display(x):
    print(x.to_string() if hasattr(x, 'to_string') else x, flush=True)

# ====================================================================================================
# notebook hücresi 3
# ====================================================================================================
import os, io, json, re, time, html, base64, hashlib, random
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import numpy as np, pandas as pd
from PIL import Image
from tqdm.auto import tqdm

# ======================================================================
# AYAR · notebook'taki TEK ayar yeri. Yalnızca ilk üç satırı değiştir.
# ======================================================================
AYAR = {
    'rapor': 'rapor_v3',                 # çıktı klasörü: eval/<rapor>/  (her yeni karşılaştırmaya yeni ad)
    'modeller': ['base', 'sft_main_cp250', 'sft_main_cp500',
                 'sft_prompt_denemesi2_cp250', 'sft_prompt_denemesi2_cp500'],   # teacher otomatik eklenir
    'judge_calistir': True,              # ÜCRETLİ: yalnızca puanlanmamış setler gönderilir

    # ---- sabitler: değiştirirsen eski sonuçlarla karşılaştırılamaz ----
    'run_adi': 'teacher_openimages_batch_v1',     # teacher soruları + görseller
    'bolme': 'split_v1',                          # 100 test görseli
    'judge_surumu': 'judge_v1', 'judge_model': 'gemini-3.8-flash',
    'judge_sicaklik': None, 'judge_max_token': 8192,
    'batch_poll_saniye': 60, 'batch_bekle_max_saat': 24,
    'seed': 42,
}
# Sabit ortam: değişen ayarlar (rapor, modeller, judge_calistir) notebook'tan JSON ile gelir
if os.environ.get('MERAKLI_AYAR'):
    AYAR.update(json.loads(Path(os.environ['MERAKLI_AYAR']).read_text(encoding='utf-8')))

# ---- buradan aşağısı ayarlardan türetilir ----
try:
    from google.colab import drive, userdata
    drive.mount('/content/drive')
    ROOT = Path('/content/drive/MyDrive/merakli_model')
except ImportError:
    userdata = None
    ROOT = Path(os.environ.get('MERAKLI_ROOT', './merakli_model'))

KOSULLAR = ['teacher'] + [k for k in AYAR['modeller'] if k != 'teacher']
RUN   = ROOT / 'runs' / AYAR['run_adi']
EVAL  = ROOT / 'eval'
JDIR  = EVAL / AYAR['judge_surumu']
RAPOR = EVAL / AYAR['rapor']

eksik = [k for k in KOSULLAR[1:] if not (EVAL / k / 'outputs.jsonl').exists()]
assert not eksik, f'outputs.jsonl yok: {eksik}. Önce SFT notebook\'unun üretim bölümünü çalıştır.'

# Rapor koruması: başka koşullarla ya da eski notebook'la üretilmiş klasörün üzerine yazılmaz.
AYAR_P = RAPOR / 'ayar.json'
if RAPOR.exists() and any(RAPOR.iterdir()):
    if not AYAR_P.exists():
        raise RuntimeError(f'{RAPOR.name} eski notebook\'tan kalma; üzerine yazılmaz. AYAR["rapor"] için yeni bir ad ver.')
    eski = json.loads(AYAR_P.read_text(encoding='utf-8'))['kosullar']
    if eski != KOSULLAR:
        raise RuntimeError(f'{RAPOR.name} başka koşullarla üretilmiş: {eski}. AYAR["rapor"] için yeni bir ad ver.')
RAPOR.mkdir(parents=True, exist_ok=True); (JDIR / 'batch').mkdir(parents=True, exist_ok=True)
AYAR_P.write_text(json.dumps({**AYAR, 'kosullar': KOSULLAR, 'utc': datetime.now(timezone.utc).isoformat()},
                             ensure_ascii=False, indent=1), encoding='utf-8')
random.seed(AYAR['seed']); np.random.seed(AYAR['seed'])
print('Koşullar:', KOSULLAR)
print('Çıktı   :', RAPOR)

# ====================================================================================================
# notebook hücresi 5
# ====================================================================================================
import sacrebleu

oku = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]

def jsonl_ekle(p, satirlar):
    with p.open('a', encoding='utf-8') as f:
        for s in satirlar: f.write(json.dumps(s, ensure_ascii=False) + '\n')
        f.flush(); os.fsync(f.fileno())

# ---------- temizlik ----------
_MD = re.compile(r'\*\*|__|`')
_PAREN = re.compile(r'\s*\([^()]*\)')

def temizle(q):
    """Biçim süslerini atar, soruyu ilk '?' işaretinde keser."""
    s = _MD.sub('', q).strip()
    s = _PAREN.sub('', s).strip()
    if '?' in s:
        s = s[:s.index('?') + 1]
    return re.sub(r'\s+', ' ', s).strip()

# ---------- biçim ----------
def kelimeler(q):
    return re.findall(r'\w+', q.lower())

def bicim_satiri(kosul, image_id, ham_sorular, raw=None):
    temiz = [temizle(q) for q in ham_sorular]
    return {
        'kosul': kosul, 'image_id': image_id,
        'uc_soru': len(ham_sorular) == 3,
        'giris_metni_var': bool(raw) and not re.match(r'^\s*1\s*[.)]', raw),
        'temizlik_degistirdi': sum(a.strip() != b for a, b in zip(ham_sorular, temiz)),
        'soru_isareti': sum(q.endswith('?') for q in temiz),
        'birebir_tekrar': len(set(temiz)) < len(temiz),
        'sorular': temiz,
    }

# ---------- chrF++ (teacher'ın aynı görseldeki 3 sorusu çoklu referans) ----------
_CHRF = sacrebleu.metrics.CHRF(word_order=2)

def chrf(h, refs):
    return _CHRF.sentence_score(h, refs).score

def chrf_satirlari(SETS, ids, kosul, sans_kaydirma=37):
    """Soru düzeyinde chrF++. Şans tabanı: aynı soru, başka bir görselin teacher sorularına karşı."""
    sat = []
    for k, i in enumerate(ids):
        refs, refs_sans = SETS['teacher'][i], SETS['teacher'][ids[(k + sans_kaydirma) % len(ids)]]
        for n, q in enumerate(SETS[kosul][i], 1):
            sat.append({'kosul': kosul, 'image_id': i, 'soru_no': n,
                        'chrf_teacher': chrf(q, refs), 'chrf_sans': chrf(q, refs_sans)})
    return sat

# ---------- bootstrap (görsel düzeyinde yeniden örnekleme) ----------
def bootstrap(degerler_gorsel, B=5000, seed=42):
    """Görsel başına bir değer (ya da eşli fark) → ortalama ve %95 GA. NaN'lar atılır."""
    x = np.asarray(degerler_gorsel, float); x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def eslesik_fark(a, b):
    m = ~(np.isnan(a) | np.isnan(b)); return bootstrap(a[m] - b[m])

def fmt(t, n=2):
    return f'{t[0]:.{n}f} [{t[1]:.{n}f}, {t[2]:.{n}f}]'

# ====================================================================================================
# notebook hücresi 7
# ====================================================================================================
SPLIT = json.loads((ROOT / 'splits' / AYAR['bolme'] / 'split.json').read_text(encoding='utf-8'))
IDS = SPLIT['test']; assert len(IDS) == 100
TEACHER = {r['image_id']: r['questions'] for r in oku(RUN / 'dataset.jsonl')}
assert all(i in TEACHER for i in IDS), 'test görsellerinden biri dataset.jsonl içinde yok'

HAM = {'teacher': {i: {'questions': TEACHER[i], 'raw': None} for i in IDS}}
for k in KOSULLAR[1:]:
    d = {r['image_id']: r for r in oku(EVAL / k / 'outputs.jsonl')}
    assert set(d) == set(IDS), f'{k}: test görselleriyle uyuşmuyor'
    HAM[k] = d

BIC = {k: [bicim_satiri(k, i, HAM[k][i]['questions'], HAM[k][i]['raw']) for i in IDS] for k in KOSULLAR}
SETS = {k: {r['image_id']: r['sorular'] for r in v} for k, v in BIC.items()}

bicim = pd.DataFrame([{
    'koşul': k, '3 soru': f"{sum(r['uc_soru'] for r in v)}/100",
    'giriş metni': sum(r['giris_metni_var'] for r in v),
    'temizlikle değişen soru': sum(r['temizlik_degistirdi'] for r in v),
    "'?' ile biten": sum(r['soru_isareti'] for r in v),
    'birebir tekrarlı set': sum(r['birebir_tekrar'] for r in v),
    'ort. kelime': round(np.mean([len(kelimeler(q)) for r in v for q in r['sorular']]), 1),
} for k, v in BIC.items()])
bicim.to_csv(RAPOR / 'bicim.csv', index=False)
with (RAPOR / 'temiz_sorular.jsonl').open('w', encoding='utf-8') as f:
    for k in KOSULLAR:
        for i in IDS: f.write(json.dumps({'kosul': k, 'image_id': i, 'questions': SETS[k][i]}, ensure_ascii=False) + '\n')
display(bicim)

# ====================================================================================================
# notebook hücresi 9
# ====================================================================================================
SORU_DF = pd.DataFrame([s for k in KOSULLAR[1:] for s in chrf_satirlari(SETS, IDS, k)])

def gorsel_ort(df, kosul, sutun):
    """Soru düzeyindeki bir sütunun görsel başına ortalaması (IDS sırasında)."""
    return df[df.kosul == kosul].groupby('image_id')[sutun].mean().reindex(IDS).to_numpy()

CHRF_TABLO = pd.DataFrame([{
    'koşul': k,
    'chrF++': fmt(bootstrap(gorsel_ort(SORU_DF, k, 'chrf_teacher')), 1),
    'şans': round(float(np.mean(gorsel_ort(SORU_DF, k, 'chrf_sans'))), 1),
    'chrF++ − şans': fmt(bootstrap(gorsel_ort(SORU_DF, k, 'chrf_teacher') - gorsel_ort(SORU_DF, k, 'chrf_sans')), 1),
} for k in KOSULLAR[1:]])
CHRF_TABLO.to_csv(RAPOR / 'chrf.csv', index=False)
display(CHRF_TABLO)

# ====================================================================================================
# notebook hücresi 11
# ====================================================================================================
import torch
from sentence_transformers import SentenceTransformer
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
MPNET = SentenceTransformer('sentence-transformers/paraphrase-multilingual-mpnet-base-v2', device=dev)
CLIP_IM = SentenceTransformer('clip-ViT-B-32', device=dev)
CLIP_TX = SentenceTransformer('sentence-transformers/clip-ViT-B-32-multilingual-v1', device=dev)
enc = lambda m, xs: m.encode(xs, convert_to_numpy=True, normalize_embeddings=True)
print('cihaz:', dev)

IE = enc(CLIP_IM, [Image.open(RUN / 'images' / f'{i}.jpg').convert('RGB') for i in tqdm(IDS, desc='görseller')])
IDX = {i: n for n, i in enumerate(IDS)}

SET_SAT, GORSEL_SAT = [], []
for k in KOSULLAR:
    for i in tqdm(IDS, desc=k):
        qs = SETS[k][i]
        if not qs: continue
        if len(qs) >= 2:
            mp = enc(MPNET, qs); S = mp @ mp.T
            ciftler = [S[a, b] for a in range(len(qs)) for b in range(a + 1, len(qs))]
            SET_SAT.append({'kosul': k, 'image_id': i, 'semantic_intra_mean': float(np.mean(ciftler)),
                            'semantic_intra_max': float(np.max(ciftler))})
        ci = IDX[i]
        for n, v in enumerate(enc(CLIP_TX, qs), 1):
            sims = IE @ v; rank = int((sims > sims[ci]).sum()) + 1
            GORSEL_SAT.append({'kosul': k, 'image_id': i, 'soru_no': n,
                               'visual_correct_image_similarity': float(sims[ci]),
                               'visual_grounding_margin': float(sims[ci] - np.delete(sims, ci).mean()),
                               'visual_source_rank': rank, 'visual_recall_at_1': float(rank == 1),
                               'visual_recall_at_5': float(rank <= 5), 'visual_mrr': 1 / rank})
SET_DF = pd.DataFrame(SET_SAT); GORSEL_DF = pd.DataFrame(GORSEL_SAT)
SORU_DF = GORSEL_DF.merge(SORU_DF, on=['kosul', 'image_id', 'soru_no'], how='left')   # teacher satırlarında chrF boş
SET_DF.to_csv(RAPOR / 'set_metrikleri.csv', index=False); SORU_DF.to_csv(RAPOR / 'soru_metrikleri.csv', index=False)

def set_dizi(kosul, sutun):
    return SET_DF[SET_DF.kosul == kosul].set_index('image_id')[sutun].reindex(IDS).to_numpy()

SET_M = ['semantic_intra_mean', 'semantic_intra_max']
GORSEL_M = ['visual_correct_image_similarity', 'visual_grounding_margin', 'visual_recall_at_1', 'visual_recall_at_5', 'visual_mrr']
satirlar = []
for k in KOSULLAR:
    s = {'koşul': k}
    for m in SET_M:
        s[m] = fmt(bootstrap(set_dizi(k, m)))
        if k != 'teacher': s[f'Δ{m}'] = fmt(eslesik_fark(set_dizi(k, m), set_dizi('teacher', m)))
    for m in GORSEL_M:
        s[m] = fmt(bootstrap(gorsel_ort(SORU_DF, k, m)), 3)
        if k != 'teacher': s[f'Δ{m}'] = fmt(eslesik_fark(gorsel_ort(SORU_DF, k, m), gorsel_ort(SORU_DF, 'teacher', m)), 3)
    satirlar.append(s)
GOMME = pd.DataFrame(satirlar); GOMME.to_csv(RAPOR / 'set_ve_gorsel.csv', index=False)
display(GOMME.set_index('koşul').T)

# ====================================================================================================
# notebook hücresi 13
# ====================================================================================================
JUDGE_PROMPTU = """Bir fotoğraf ve bu fotoğraf için yazılmış 3 soru göreceksin. Görevin, her soruyu aşağıdaki merak tanımına göre beş ölçütle puanlamak. Her soruyu ayrı ayrı değerlendir.

=== MERAK TANIMI ===

MERAK
Merak, görünenin ötesini arzulamaktır. Bir fotoğraf yalnızca bir anı gösterir. O anın neden
yaşandığını, öncesinde ne olduğunu, sonrasında ne olacağını, insanların birbirine ne olduğunu,
ne hissettiklerini ya da ne amaçladıklarını göstermez. Fotoğrafa bakan biri gördüğü şeyden yola
çıkar ve görmediği bu boşluğu merak eder.

MERAK SORUSU
Merak sorusu bu boşluğa yönelen sorudur:

- Görünenden doğar: Fotoğrafta gerçekten görülen bir şey bu soruyu sordurur.

- Görünenin ötesine gider: Cevabı fotoğrafa bakarak okunamaz. Fotoğrafta zaten görülen bir şeyi
  (renk, sayı, ne giyildiği, ne tutulduğu, ne yapıldığı) sormak merak değildir. Yalnızca kadrajın
  dışında kalan bir şeyi (bakılan yer, gidilen yer) sormak da bu boşluğa yönelmek değildir.

- Varsayımda bulunmaz: Merak, bilmediğini kabul etmektir. Merak sorusu yalnızca fotoğrafta görülen
  ya da görülenden açıkça çıkarılabilen şeyleri öncül olarak kullanır; fotoğrafta okunabilen
  yazılar da görülen sayılır. Fotoğrafta dayanağı olmayan bir olayı, kimliği, ilişkiyi ya da
  sonucu doğru kabul etmez; bilinmeyeni iddia etmez, sorar. Kendi tahminlerini soruya seçenek
  olarak koymaz, yani "… mi, yoksa … mi?" biçiminde değildir; meraklı biri cevabı bilmediği için
  açık sorar. Fotoğraf tanıdık gelse bile yalnızca fotoğraftaki kanıta dayanır.

- Sahneyi anlamaya bir şey katar: Cevabı öğrenmek, bu anı nasıl anladığımızı değiştirir. Yalnızca
  bir ad isteyen ansiklopedi sorguları, her fotoğrafa aynen sorulabilecek kalıp sorular ve
  uzmanlık gerektiren teknik ayrıntılar bu yüzden merak sorusu sayılmaz.

- Doğal ve kısadır: Bir insanın yanındakine soracağı gibi, en fazla 15 kelimelik sade Türkçe.

=== ÖLÇÜTLER ===

gecersiz_onkabul: Sorunun öncülleri fotoğrafa ne kadar dayanıyor? Öncülleri fotoğrafta görülen ve okunabilen şeylerle karşılaştır.
- 0: Sorunun bütün öncülleri fotoğrafta görülüyor ya da okunabiliyor.
- 1: Öncüllerden biri, fotoğraftaki ipuçlarından makul biçimde çıkarılmış bir yorum.
- 2: Öncüllerden biri fotoğrafta dayanağı olmayan bir olay, kimlik, ilişki ya da sonuç; ya da soru, seçenek biçiminde bir tahmin içeriyor ("… mi, yoksa … mi?").

bosluk_derinligi: Soru, fotoğrafın göstermediği bir şeye ne kadar yöneliyor?
- 0: Sorunun cevabı fotoğrafta görülüyor (renk, sayı, giysi, tutulan nesne, yapılan eylem).
- 1: Soru, görünenden kısa bir yorum ya da tahmin istiyor ("mutlu mu?", "yorgun mu?") ya da yalnızca kadraj dışındaki bir yeri soruyor.
- 2: Soru, fotoğrafın göstermediği bir bilgiyi hedefliyor: neden, amaç, niyet, öncesi ya da sonrası, ilişki, duygu.

anlam_katkisi: Cevabı öğrenmek, bu anı anlamamızı ne kadar değiştirir?
- 0: Cevap yalnızca bir ad, marka, tarih ya da yer adı verir; ya da soru her fotoğrafa sorulabilecek bir kalıp ya da uzmanlık gerektiren teknik bir ayrıntıdır.
- 1: Cevap, sahneyle ilgili küçük bir şey katar.
- 2: Cevap, bu anda ne olduğunu, kişilerin ya da hayvanların neden böyle davrandığını veya aralarındaki ilişkiyi anlamamızı belirgin biçimde değiştirir.

merak_uyandirma: Fotoğrafa bakan biri bu sorunun cevabını ne kadar öğrenmek ister? Bu ölçütte yalnızca cevabı öğrenme isteğine bak.
- 1: Pek istemez.
- 2: Biraz ister.
- 3: Gerçekten ister; fotoğrafa bakınca insanın aklına gelen bir soru.

genel_puan: Merak tanımının bütün maddelerine (doğallık ve kısalık dahil) birlikte bakıldığında, soru ne kadar başarılı bir merak sorusu?
- 1: Merak sorusu değil.
- 2: Zayıf.
- 3: Kabul edilebilir.
- 4: İyi.
- 5: Örnek bir merak sorusu.

Türkçesi bozuk bir soruyu anlaşılabildiği kadarıyla puanla.

=== ÇIKTI ===
Yalnızca JSON döndür. "degerlendirmeler" listesinde her soru için bir nesne olsun. Her nesnede soru_no (sorunun numarası) ve beş ölçütün adı ile puanı bulunsun."""

JUDGE_SHA = hashlib.sha256(JUDGE_PROMPTU.encode('utf-8')).hexdigest()
ALANLAR = {'gecersiz_onkabul': (0, 2), 'bosluk_derinligi': (0, 2), 'anlam_katkisi': (0, 2),
           'merak_uyandirma': (1, 3), 'genel_puan': (1, 5)}
SEMA = {'type': 'OBJECT', 'required': ['degerlendirmeler'], 'properties': {'degerlendirmeler': {
    'type': 'ARRAY', 'items': {'type': 'OBJECT', 'required': ['soru_no', *ALANLAR],
                               'properties': {a: {'type': 'INTEGER'} for a in ['soru_no', *ALANLAR]}}}}}
(JDIR / 'prompt.json').write_text(json.dumps({'surum': AYAR['judge_surumu'], 'model': AYAR['judge_model'],
    'sicaklik': AYAR['judge_sicaklik'], 'sha256': JUDGE_SHA, 'prompt': JUDGE_PROMPTU, 'sema': SEMA},
    ensure_ascii=False, indent=1), encoding='utf-8')
print('judge prompt sha:', JUDGE_SHA[:16])

# ====================================================================================================
# notebook hücresi 14
# ====================================================================================================
from google import genai
from google.genai import types

SON = JDIR / 'sonuclar.jsonl'; JOBS_P = JDIR / 'batch_jobs.jsonl'; HATA = JDIR / 'hatalar.jsonl'
_FAIL = ('JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'JOB_STATE_EXPIRED')
_CLIENT = None

def client_get():
    global _CLIENT
    if _CLIENT is None:
        key = None
        if userdata is not None:
            try: key = userdata.get('GEMINI_API_KEY')
            except Exception: pass
        key = key or os.environ.get('GEMINI_API_KEY')
        if not key: raise RuntimeError('GEMINI_API_KEY Colab Secrets içinde yok.')
        _CLIENT = genai.Client(api_key=key.strip(), http_options=types.HttpOptions(timeout=180000))
    return _CLIENT

def uretim_ayari():
    g = {'max_output_tokens': AYAR['judge_max_token'], 'response_mime_type': 'application/json', 'response_schema': SEMA}
    if AYAR['judge_sicaklik'] is not None: g['temperature'] = AYAR['judge_sicaklik']
    return g

def soru_metni(qs): return 'SORULAR\n' + '\n'.join(f'{n}. {q}' for n, q in enumerate(qs, 1))
def jpeg(i): return (RUN / 'images' / f'{i}.jpg').read_bytes()
def anahtar(k, i): return f'{k}::{i}'

def dogrula(veri, n):
    d = veri.get('degerlendirmeler') if isinstance(veri, dict) else None
    if not isinstance(d, list) or len(d) != n: raise ValueError(f'{n} değerlendirme bekleniyordu: {str(veri)[:200]}')
    d = sorted(d, key=lambda x: x.get('soru_no', 0))
    if [r.get('soru_no') for r in d] != list(range(1, n + 1)): raise ValueError(f'soru_no bozuk: {[r.get("soru_no") for r in d]}')
    for r in d:
        for a, (lo, hi) in ALANLAR.items():
            v = r.get(a)
            if type(v) is not int or not lo <= v <= hi: raise ValueError(f'{a}={v!r} aralık dışı')
    return [{'soru_no': r['soru_no'], **{a: r[a] for a in ALANLAR}} for r in d]

_DIS = {}
def sorular(k, i):
    """Temiz sorular. Bu raporda olmayan bir koşulun bekleyen batch sonucu gelirse diskteki çıktısından okunur."""
    if k in SETS: return SETS[k][i]
    if k not in _DIS:
        _DIS[k] = {r['image_id']: [temizle(q) for q in r['questions']] for r in oku(EVAL / k / 'outputs.jsonl')}
    return _DIS[k][i]

def sonuc_satirlari(k, i, degerlendirmeler, meta):
    return [{'kosul': k, 'image_id': i, 'soru': sorular(k, i)[r['soru_no'] - 1], **r, 'tekrar_no': 1,
             'judge_surumu': AYAR['judge_surumu'], 'judge_sha': JUDGE_SHA, **meta} for r in degerlendirmeler]

def onbellek_kontrol():
    """Önbellekteki puanlar şimdiki sorulara mı ait? Prompt aynı mı?"""
    if not SON.exists(): return
    shalar, uyusmaz = set(), set()
    for r in oku(SON):
        shalar.add(r.get('judge_sha'))
        k, i, n = r['kosul'], r['image_id'], r['soru_no']
        if k in SETS and i in SETS[k] and (n > len(SETS[k][i]) or SETS[k][i][n - 1] != r['soru']):
            uyusmaz.add(k)
    if shalar != {JUDGE_SHA}:
        raise RuntimeError('Judge prompt\'u önbellektekinden farklı. Prompt değiştiyse AYAR["judge_surumu"] değerini artır.')
    if uyusmaz:
        raise RuntimeError(f'Şu koşulların çıktıları puanlandıktan sonra değişmiş: {sorted(uyusmaz)}. '
                           'Eski puanlar bunlara ait değil; koşula yeni bir ad ver.')

def jobs():
    j = {}
    for r in (oku(JOBS_P) if JOBS_P.exists() else []): j[r['job']] = r
    return j
def job_yaz(r): jsonl_ekle(JOBS_P, [{**r, 'utc': datetime.now(timezone.utc).isoformat()}])
def yapilanlar(): return {(r['kosul'], r['image_id']) for r in oku(SON)} if SON.exists() else set()
def hata_sayisi(): return Counter(r['anahtar'] for r in oku(HATA)) if HATA.exists() else Counter()

def batch_gonder(ciftler):
    ciftler = list(ciftler); random.Random(AYAR['seed'] + len(jobs())).shuffle(ciftler)   # koşullar karışık sırada
    ad = f"{AYAR['judge_surumu']}_{len(jobs()) + 1:03d}"
    p = JDIR / 'batch' / f'{ad}.jsonl'
    with p.open('w', encoding='utf-8') as f:
        for k, i in ciftler:
            req = {'key': anahtar(k, i), 'request': {
                'contents': [{'role': 'user', 'parts': [
                    {'text': JUDGE_PROMPTU},
                    {'inline_data': {'mime_type': 'image/jpeg', 'data': base64.b64encode(jpeg(i)).decode()}},
                    {'text': soru_metni(SETS[k][i])}]}],
                'generation_config': uretim_ayari()}}
            f.write(json.dumps(req, ensure_ascii=False) + '\n')
    c = client_get()
    up = c.files.upload(file=str(p), config=types.UploadFileConfig(display_name=ad, mime_type='jsonl'))
    job = c.batches.create(model=AYAR['judge_model'], src=up.name, config={'display_name': ad})
    job_yaz({'job': job.name, 'ad': ad, 'anahtarlar': [anahtar(k, i) for k, i in ciftler], 'durum': 'SUBMITTED', 'uygulandi': False})
    print(f'Batch gönderildi: {job.name} | {len(ciftler)} istek | {p.stat().st_size / 1e6:.1f} MB')

def _metin(resp):
    c0 = (resp.get('candidates') or [{}])[0]
    parts = (c0.get('content') or {}).get('parts') or []
    return ''.join(p.get('text', '') for p in parts if isinstance(p, dict) and not p.get('thought')), c0

def batch_uygula(j, job):
    satirlar = [json.loads(l) for l in client_get().files.download(file=job.dest.file_name).decode('utf-8').splitlines() if l.strip()]
    yap = yapilanlar(); ok = bad = 0
    for s in satirlar:
        k, i = s['key'].split('::')
        if (k, i) in yap: continue
        try:
            resp = s.get('response') or {}
            metin, c0 = _metin(resp)
            if not metin: raise ValueError(f"boş yanıt: {str(s.get('error'))[:150]} finish={c0.get('finishReason')}")
            d = dogrula(json.loads(metin), len(sorular(k, i)))
            um = resp.get('usageMetadata') or {}
            meta = {'model_version': resp.get('modelVersion'), 'batch': True,
                    'usage': {'girdi': um.get('promptTokenCount'), 'cikti': um.get('candidatesTokenCount'),
                              'dusunme': um.get('thoughtsTokenCount')}}
            jsonl_ekle(SON, sonuc_satirlari(k, i, d, meta)); ok += 1
        except Exception as e:
            jsonl_ekle(HATA, [{'anahtar': s['key'], 'hata': str(e)[:500], 'job': j['job']}]); bad += 1
    job_yaz({**j, 'durum': job.state.name, 'uygulandi': True, 'basarili': ok, 'hatali': bad})
    print(f"{j['ad']}: {ok} başarılı, {bad} hatalı")

def eksik_setler():
    yap = yapilanlar()
    return [(k, i) for k in KOSULLAR for i in IDS if (k, i) not in yap and SETS[k][i]]

def judge_calistir():
    t0 = time.time()
    while True:
        bekleyen = False
        for name, j in jobs().items():
            if j.get('uygulandi'): continue
            job = client_get().batches.get(name=name); st = job.state.name
            if st == 'JOB_STATE_SUCCEEDED': batch_uygula(j, job)
            elif st in _FAIL: job_yaz({**j, 'durum': st, 'uygulandi': True}); print(name, st)
            else: bekleyen = True; print(f"{j['ad']}: {st} ({(time.time() - t0) / 60:.0f} dk)")
        if bekleyen:
            if time.time() - t0 > AYAR['batch_bekle_max_saat'] * 3600: print('Bekleme süresi doldu; hücreyi sonra yeniden çalıştır.'); return
            time.sleep(AYAR['batch_poll_saniye']); continue
        eksik, hs = eksik_setler(), hata_sayisi()
        tekrar = [(k, i) for k, i in eksik if hs[anahtar(k, i)] < 3]
        if not eksik: print('Judge tamamlandı.'); return
        if not tekrar: print(f'{len(eksik)} set 3 denemede başarısız; hatalar.jsonl'); return
        batch_gonder(tekrar)

onbellek_kontrol()
print('Puanlanmamış set:', Counter(k for k, _ in eksik_setler()) or 'yok')
if AYAR['judge_calistir']: judge_calistir()
else: print('Judge kapalı (AYAR["judge_calistir"] = False). Eksik setler özette "puan yok" görünür.')

# ====================================================================================================
# notebook hücresi 16
# ====================================================================================================
import matplotlib.pyplot as plt
J = pd.DataFrame(oku(SON)) if SON.exists() else pd.DataFrame(columns=['kosul', 'image_id', 'soru_no', *ALANLAR])
J = J[J.kosul.isin(KOSULLAR) & J.image_id.isin(IDS)].drop_duplicates(['kosul', 'image_id', 'soru_no'])
puanli = J.groupby('kosul').image_id.nunique().reindex(KOSULLAR, fill_value=0)
print('Puanlı görsel sayısı:', puanli.to_dict())

if J.empty:
    print('Judge sonucu yok.')
else:
    SORU_DF = SORU_DF.drop(columns=[a for a in ALANLAR if a in SORU_DF.columns]) \
                     .merge(J[['kosul', 'image_id', 'soru_no', *ALANLAR]], on=['kosul', 'image_id', 'soru_no'], how='left')
    SORU_DF.to_csv(RAPOR / 'soru_metrikleri.csv', index=False)

    DAGILIM = {}
    for a, (lo, hi) in ALANLAR.items():
        t = pd.crosstab(J.kosul, J[a], normalize='index').reindex(index=KOSULLAR, columns=range(lo, hi + 1), fill_value=0)
        DAGILIM[a] = (100 * t).round(1); DAGILIM[a].to_csv(RAPOR / f'dagilim_{a}.csv')
        print(f'\n{a} (% soru)'); display(DAGILIM[a])

    fig, axs = plt.subplots(1, len(ALANLAR), figsize=(4.2 * len(ALANLAR), 0.5 * len(KOSULLAR) + 2), sharey=True)
    for ax, (a, t) in zip(axs, DAGILIM.items()):
        sol = np.zeros(len(t)); renk = plt.cm.RdYlGn(np.linspace(0.1, 0.9, t.shape[1]))
        if a == 'gecersiz_onkabul': renk = renk[::-1]          # önkabulde 0 iyi
        for c, col in zip(t.columns, renk):
            ax.barh(t.index, t[c], left=sol, color=col, label=str(c)); sol += t[c].to_numpy()
        ax.set_title(a, fontsize=10); ax.set_xlim(0, 100); ax.invert_yaxis()
        ax.legend(fontsize=7, ncol=t.shape[1], loc='upper center', bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.suptitle('Judge puan dağılımları (% soru)', fontsize=11); fig.tight_layout()
    fig.savefig(RAPOR / 'judge_dagilimlari.png', dpi=150); plt.close(fig)

    def jdizi(k, a): return J[J.kosul == k].groupby('image_id')[a].mean().reindex(IDS).to_numpy()
    JUDGE_ORT = pd.DataFrame([{'koşul': k, **{a: fmt(bootstrap(jdizi(k, a))) for a in ALANLAR},
                               **({f'Δ{a}': fmt(eslesik_fark(jdizi(k, a), jdizi('teacher', a))) for a in ALANLAR} if k != 'teacher' else {})}
                              for k in KOSULLAR if puanli[k] > 0])
    JUDGE_ORT.to_csv(RAPOR / 'judge_ortalamalar.csv', index=False)
    display(JUDGE_ORT.set_index('koşul').T)

parcalar = [f"# Değerlendirme özeti ({AYAR['rapor']})\n",
            f"- Tarih (UTC): {datetime.now(timezone.utc).isoformat()}",
            f"- Koşullar: {', '.join(KOSULLAR)}",
            f"- Judge: {AYAR['judge_model']} · {AYAR['judge_surumu']} · sha {JUDGE_SHA[:16]} · puanlı görsel {puanli.to_dict()}",
            "- Ortalamalar: [%95 GA], görsel düzeyinde bootstrap; Δ = teacher'la eşli fark.\n",
            '## Biçim\n', bicim.to_markdown(index=False), '\n## chrF++\n', CHRF_TABLO.to_markdown(index=False),
            '\n## Set içi benzerlik ve görsele aitlik\n', GOMME.set_index('koşul').T.to_markdown()]
if not J.empty:
    parcalar += ['\n## Judge ortalamaları\n', JUDGE_ORT.set_index('koşul').T.to_markdown(), '\n## Judge dağılımları (% soru)\n']
    for a, t in DAGILIM.items(): parcalar += [f'\n### {a}\n', t.to_markdown()]
(RAPOR / 'ozet.md').write_text('\n'.join(parcalar) + '\n', encoding='utf-8')
print('Kaydedildi:', RAPOR / 'ozet.md')

# ====================================================================================================
# notebook hücresi 18
# ====================================================================================================
GORSEL_PX = 520          # en uzun kenar; sayfa boyutunu küçük tutmak için
META = {r['image_id']: r for r in oku(RUN / 'dataset.jsonl')}
PUAN = {(r['kosul'], r['image_id'], int(r['soru_no'])): {a: int(r[a]) for a in ALANLAR} for r in J.to_dict('records')}

def gorsel_b64(i):
    with Image.open(RUN / 'images' / f'{i}.jpg') as im:
        im = im.convert('RGB'); im.thumbnail((GORSEL_PX, GORSEL_PX))
        b = io.BytesIO(); im.save(b, 'JPEG', quality=80)
    return base64.b64encode(b.getvalue()).decode()

kayitlar = []
for n, i in enumerate(tqdm(IDS, desc='galeri'), 1):
    m = META.get(i, {})
    kos = {k: [{'q': q, **PUAN.get((k, i, j), {})} for j, q in enumerate(SETS[k][i], 1)] for k in KOSULLAR}
    kayitlar.append({'no': n, 'id': i, 'img': gorsel_b64(i), 'author': m.get('author', ''),
                     'url': m.get('landing_url', ''), 'license': m.get('license', ''), 'kos': kos})

SAYFA = '''<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__BASLIK__</title>
<style>
:root { --bg:#f5f9f5; --kart:#fff; --ink:#13261b; --ink2:#3b5446; --muted:#677d70; --line:#d6e5da; --accent:#1d6b40;
  --uyari:#a14a00; --uyari-soft:#fdf0e3; color-scheme: light; }
@media (prefers-color-scheme: dark) { :root { --bg:#0d1712; --kart:#13211a; --ink:#e4f1e8; --ink2:#b6ccbe; --muted:#8ca597; --line:#27392e;
  --accent:#74c08f; --uyari:#f2a65a; --uyari-soft:#2d1f10; color-scheme: dark; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:3px solid var(--accent); padding:14px 20px; display:grid; gap:10px; }
h1 { margin:0; font:650 22px/1.2 Georgia, serif; }
.kontrol { display:flex; flex-wrap:wrap; gap:8px 16px; align-items:center; font-size:14px; }
.kontrol label { display:flex; gap:6px; align-items:center; cursor:pointer; }
.kontrol select { font:inherit; padding:3px 6px; border-radius:6px; border:1px solid var(--line); background:var(--kart); color:var(--ink); }
.chip { display:inline-block; color:#fff; font-weight:600; font-size:12px; padding:1px 9px; border-radius:999px; white-space:nowrap; }
.lejant { font-size:13px; color:var(--muted); }
main { max-width:1280px; margin:0 auto; padding:20px; display:grid; gap:22px; }
.gorsel { background:var(--kart); border:1px solid var(--line); border-radius:12px; padding:16px; display:grid; grid-template-columns:minmax(260px,380px) 1fr; gap:18px; }
.gorsel figure { margin:0; display:grid; gap:6px; align-content:start; position:sticky; top:150px; }
.gorsel img { width:100%; border-radius:8px; display:block; }
.gorsel figcaption { font-size:12px; color:var(--muted); }
.gorsel figcaption a { color:inherit; }
.sorular { display:grid; gap:10px; }
.kosul { display:grid; gap:4px; }
.kosul[hidden] { display:none; }
.satir { display:grid; grid-template-columns:1fr auto; gap:10px; align-items:baseline; padding:6px 10px; border-radius:8px; background:var(--bg); }
.satir.dayanaksiz { background:var(--uyari-soft); }
.satir .q { font-family:Georgia, serif; font-size:15.5px; }
.puan { display:flex; gap:4px; font:12px ui-monospace, monospace; color:var(--ink2); white-space:nowrap; }
.puan span { padding:0 5px; border-radius:4px; background:var(--kart); border:1px solid var(--line); }
.puan .g { font-weight:700; color:#fff; border:none; }
.puan .g.g1{background:#b23b2e} .puan .g.g2{background:#c56a1a} .puan .g.g3{background:#7d8c84} .puan .g.g4{background:#2e8a55} .puan .g.g5{background:#0f4a2b}
.puan .o2 { color:var(--uyari); font-weight:700; border-color:var(--uyari); }
.no { font:600 13px ui-monospace, monospace; color:var(--muted); }
@media (max-width:760px) { .gorsel { grid-template-columns:1fr; } .gorsel figure { position:static; } .satir { grid-template-columns:1fr; } }
</style></head><body>
<header>
  <h1>__BASLIK__</h1>
  <div class="kontrol" id="kontrol"><span>Göster:</span></div>
  <div class="kontrol">
    <label>Sırala <select id="sirala"><option value="no">test sırası</option></select></label>
    <label><input type="checkbox" id="onkabul"> yalnızca dayanaksız öncüllü soru içeren görseller</label>
    <span class="lejant" id="sayac"></span>
  </div>
  <div class="lejant">Puanlar: <b>Ö</b> geçersiz önkabul (0–2, düşük iyi) · <b>D</b> boşluk derinliği (0–2) · <b>K</b> anlam katkısı (0–2) · <b>M</b> merak uyandırma (1–3) · renkli kutu = genel puan (1–5). Turuncu satır = dayanaksız öncül (Ö = 2).</div>
</header>
<main id="liste"></main>
<script id="veri" type="application/json">__VERI__</script>
<script>
const VERI = JSON.parse(document.getElementById('veri').textContent);
const K = __K__, TUM = __TUM__;
const RENK = ['#6250d6', '#eb6834', '#1b9e6e', '#2a78d6', '#008300', '#c2185b', '#8d6e00', '#00838f', '#6d4c41', '#5e35b1'];
const renk = k => RENK[TUM.indexOf(k) % RENK.length];
const chip = k => `<span class="chip" style="background:${renk(k)}">${esc(k)}</span>`;
const goster = new Set(K);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const ort = (r, k) => { const a = r.kos[k].filter(x => x.genel_puan != null).map(x => x.genel_puan); return a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN; };

const kontrol = document.getElementById('kontrol');
K.forEach(k => {
  const l = document.createElement('label');
  l.innerHTML = `<input type="checkbox" checked data-k="${esc(k)}"> ${chip(k)}`;
  kontrol.appendChild(l);
});
const sel = document.getElementById('sirala');
K.forEach(k => { sel.add(new Option(`${k} genel puanı (düşükten yükseğe)`, 'a:' + k)); sel.add(new Option(`${k} genel puanı (yüksekten düşüğe)`, 'd:' + k)); });
if (K.includes('teacher')) K.filter(k => k !== 'teacher').forEach(k => sel.add(new Option(`teacher − ${k} farkı (en büyük önce)`, 'f:' + k)));

kontrol.addEventListener('change', e => { const k = e.target.dataset.k; if (!k) return; e.target.checked ? goster.add(k) : goster.delete(k); ciz(); });
sel.addEventListener('change', ciz);
document.getElementById('onkabul').addEventListener('change', ciz);

function soruHtml(s) {
  const p = s.genel_puan == null ? '<span>puan yok</span>' :
    `<span class="${s.gecersiz_onkabul === 2 ? 'o2' : ''}" title="geçersiz önkabul">Ö ${s.gecersiz_onkabul}</span><span title="boşluk derinliği">D ${s.bosluk_derinligi}</span>` +
    `<span title="anlam katkısı">K ${s.anlam_katkisi}</span><span title="merak uyandırma">M ${s.merak_uyandirma}</span><span class="g g${s.genel_puan}" title="genel puan">${s.genel_puan}</span>`;
  return `<div class="satir ${s.gecersiz_onkabul === 2 ? 'dayanaksiz' : ''}"><span class="q">${esc(s.q)}</span><span class="puan">${p}</span></div>`;
}

function ciz() {
  let r = VERI.slice();
  if (document.getElementById('onkabul').checked)
    r = r.filter(x => K.some(k => goster.has(k) && x.kos[k].some(s => s.gecersiz_onkabul === 2)));
  const [t, k] = sel.value.split(':');
  const z = (v, d) => isNaN(v) ? d : v;
  if (t === 'a') r.sort((a, b) => z(ort(a, k), 99) - z(ort(b, k), 99));
  if (t === 'd') r.sort((a, b) => z(ort(b, k), -99) - z(ort(a, k), -99));
  if (t === 'f') r.sort((a, b) => z(ort(b, 'teacher') - ort(b, k), -99) - z(ort(a, 'teacher') - ort(a, k), -99));
  document.getElementById('sayac').textContent = `${r.length} görsel`;
  document.getElementById('liste').innerHTML = r.map(x => `
    <article class="gorsel" id="g${x.no}">
      <figure><img loading="lazy" src="data:image/jpeg;base64,${x.img}" alt="Test görseli ${x.no}">
        <figcaption><span class="no">#${x.no} · ${x.id}</span><br>${x.author ? 'Fotoğraf: ' + esc(x.author) : ''}${x.url ? ` · <a href="${esc(x.url)}">kaynak</a>` : ''}${x.license ? ` · <a href="${esc(x.license)}">lisans</a>` : ''}</figcaption></figure>
      <div class="sorular">${K.map(k => `<div class="kosul" ${goster.has(k) ? '' : 'hidden'}><div>${chip(k)}${isNaN(ort(x, k)) ? '' : ` <span class="lejant">genel ort. ${ort(x, k).toFixed(2)}</span>`}</div>${x.kos[k].map(soruHtml).join('')}</div>`).join('')}</div>
    </article>`).join('');
}
ciz();
</script></body></html>'''

def sayfa(kayit, kosullar, baslik):
    veri = json.dumps(kayit, ensure_ascii=False).replace('</', '<\\/')
    return (SAYFA.replace('__BASLIK__', html.escape(baslik))
                 .replace('__K__', json.dumps(kosullar, ensure_ascii=False))
                 .replace('__TUM__', json.dumps(KOSULLAR, ensure_ascii=False))
                 .replace('__VERI__', veri))                      # veri en son: içindeki metne dokunulmaz

def yaz(p, metin):
    p.write_text(metin, encoding='utf-8'); print(f'Yazıldı: {p} ({p.stat().st_size / 1e6:.1f} MB)')

baslik = f"Soru galerisi · {AYAR['rapor']} · {len(IDS)} test görseli"
yaz(RAPOR / 'soru_galerisi.html', sayfa(kayitlar, KOSULLAR, baslik))
for k in KOSULLAR:
    tek = [{**r, 'kos': {k: r['kos'][k]}} for r in kayitlar]
    yaz(RAPOR / f'soru_galerisi_{k}.html', sayfa(tek, [k], f"Soru galerisi · {k} · {AYAR['rapor']}"))
