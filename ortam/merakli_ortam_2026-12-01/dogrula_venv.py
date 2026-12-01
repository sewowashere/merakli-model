"""merakli_ortam_2026-12-01 · Sabit ortamın (venv) paketlerini hedef listelerle birebir karşılaştırır, torch'un GERÇEKTE yüklediği
CUDA kütüphanelerinin venv'den geldiğini kontrol eder ve GPU/sürücü bilgisini yazar.
Kullanım: <venv>/bin/merakli-python dogrula_venv.py [--json cikti.json]
Fark varsa çıkış kodu 1."""
import json, os, platform, subprocess, sys, hashlib
from pathlib import Path

D = Path(__file__).resolve().parent
norm = lambda ad: ad.lower().replace('_', '-').replace('.', '-')
def oku(p):
    return {norm(l.split('==')[0]): l.split('==')[1].strip() for l in p.read_text().splitlines()
            if l.strip() and not l.startswith('#')}

hedef = oku(D / 'requirements_tam.txt')
BEKLENEN_SHA = (D / 'beklenen_freeze_sha256.txt').read_text().strip()
uv = subprocess.run(['uv', 'pip', 'freeze', '--python', sys.executable], capture_output=True, text=True, check=True).stdout
kurulu = {norm(l.split('==')[0]): l.split('==')[1].strip() for l in uv.splitlines() if '==' in l}

eksik = sorted(f'{a}=={v}' for a, v in hedef.items() if kurulu.get(a) != v)
fazla = sorted(f'{a}=={v}' for a, v in kurulu.items() if a not in hedef)
surucu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,power.limit', '--format=csv,noheader'],
                        capture_output=True, text=True).stdout.strip()

hatalar = []
try:
    import torch
    torch_hata = None
except Exception as e:  # ör. sistemdeki eski NCCL'in araya girmesi
    torch, torch_hata = None, f'{type(e).__name__}: {e}'
    hatalar.append('torch yüklenemedi: ' + torch_hata)

# torch'un süreçte gerçekte yüklediği CUDA kütüphaneleri (cuBLAS + cuDNN'i yüklemek için küçük bir iş)
yuklenen = {}; cudnn_v = nccl_v = None
if torch is not None and torch.cuda.is_available():
    a = torch.ones(64, 64, device='cuda'); (a @ a).sum().item()
    try:
        torch.nn.functional.conv2d(torch.ones(1, 1, 8, 8, device='cuda'), torch.ones(1, 1, 3, 3, device='cuda')).sum().item()
    except Exception as e:
        hatalar.append(f'cuDNN ile conv çalışmadı: {str(e).splitlines()[0]}')
    for satir in open('/proc/self/maps'):
        yol = satir.split()[-1] if '/' in satir else ''
        ad = os.path.basename(yol)
        for k in ('libcublas', 'libcublasLt', 'libcudnn.so', 'libcudnn_engines', 'libnccl', 'libcudart',
                  'libnvrtc.so', 'libnvJitLink', 'libcusparse.so', 'libcuda.so'):
            if ad.startswith(k):
                yuklenen[ad] = yol
    # torch'un çalışırken gördüğü sürümler hedef listedeki cu13 paketleriyle aynı mı?
    try:
        cudnn_v = torch.backends.cudnn.version()
    except Exception as e:
        cudnn_v = None; hatalar.append(f'cuDNN: {e}')
    h = hedef['nvidia-cudnn-cu13'].split('.')
    if cudnn_v is not None and cudnn_v != int(h[0]) * 10000 + int(h[1]) * 100 + int(h[2]):
        hatalar.append(f'cuDNN çalışma sürümü {cudnn_v}, hedef {hedef["nvidia-cudnn-cu13"]}')
    nccl_v = '.'.join(map(str, torch.cuda.nccl.version()))
    if not hedef['nvidia-nccl-cu13'].startswith(nccl_v):
        hatalar.append(f'NCCL çalışma sürümü {nccl_v}, hedef {hedef["nvidia-nccl-cu13"]}')
    venv = str(Path(sys.prefix).resolve())
    for ad, yol in sorted(yuklenen.items()):
        if not ad.startswith('libcuda.so') and not str(Path(yol).resolve()).startswith(venv):
            hatalar.append(f'{ad} venv dışından yüklendi: {yol}')

bilgi = {'python': platform.python_version(), 'python_yolu': sys.executable,
         'paket_sayisi': len(kurulu), 'hedef_paket_sayisi': len(hedef),
         'freeze_sha256': hashlib.sha256('\n'.join(sorted(f'{a}=={v}' for a, v in kurulu.items())).encode()).hexdigest(),
         'torch': getattr(torch, '__version__', None), 'torch_cuda': torch.version.cuda if torch else None,
         'cudnn': cudnn_v if yuklenen else None, 'nccl': nccl_v if yuklenen else None,
         'cuda_kullanilabilir': bool(torch and torch.cuda.is_available()),
         'gpu_surucu_guc': surucu, 'ld_library_path': os.environ.get('LD_LIBRARY_PATH'),
         'ld_library_path_colab_orijinal': os.environ.get('MERAKLI_LD_ORIJINAL'),
         'yuklenen_cuda_kutuphaneleri': yuklenen,
         'eksik_ya_da_farkli': eksik, 'fazla': fazla, 'hatalar': hatalar}
print(f"Python {bilgi['python']} · {len(kurulu)} paket (hedef {len(hedef)}) · torch {bilgi['torch']} · "
      f"CUDA {'var' if bilgi['cuda_kullanilabilir'] else 'YOK'} · {surucu or 'GPU yok'}")
for ad, yol in sorted(yuklenen.items()): print(f'  yüklenen {ad:28s} {yol}')
for l in eksik: print('  EKSİK/FARKLI :', l)
for l in fazla: print('  FAZLA        :', l)
for l in hatalar: print('  HATA         :', l)
bilgi['ortam'] = D.name; bilgi['beklenen_freeze_sha256'] = BEKLENEN_SHA
print(f"freeze sha256: {bilgi['freeze_sha256']}  (beklenen {BEKLENEN_SHA}) {'✓' if bilgi['freeze_sha256'] == BEKLENEN_SHA else '✗'}")
if bilgi['freeze_sha256'] != BEKLENEN_SHA: hatalar.append('freeze sha256 beklenenden farklı')
if '--json' in sys.argv:
    Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(bilgi, ensure_ascii=False, indent=1))
if eksik or fazla or hatalar or bilgi['python'] != (D / 'python_surumu.txt').read_text().strip():
    print('✗ Ortam hedeften FARKLI'); sys.exit(1)
print('✓ Ortam hedefle birebir aynı (Python + bütün paketler + CUDA kütüphaneleri venv\'den)')
