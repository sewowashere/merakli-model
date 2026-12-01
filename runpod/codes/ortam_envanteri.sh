#!/usr/bin/env bash
# Meraklı Model · RunPod ortam envanteri
# Çalışan eğitime dokunmaz: GPU'da hiçbir şey çalıştırmaz, düşük öncelikle (nice) çalışır, sadece okur.
# Kullanım:  bash /workspace/ortam_envanteri.sh
# Çıktı:     /workspace/ortam_envanteri.tar.gz  (indir, bana gönder)
set -u
OUT=/workspace/ortam_envanteri
rm -rf "$OUT"; mkdir -p "$OUT"
PY=/usr/local/bin/python          # eğitimlerin çalıştığı Python
[ -x "$PY" ] || PY=$(command -v python3)
renice -n 19 $$ >/dev/null 2>&1
bolum() { echo -e "\n===== $1 =====" >> "$OUT/00_ozet.txt"; }
calis() { echo "\$ $*" >> "$OUT/00_ozet.txt"; "$@" >> "$OUT/00_ozet.txt" 2>&1; }

echo "Envanter: $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/00_ozet.txt"

bolum "İşletim sistemi"
calis cat /etc/os-release
calis uname -r
calis nproc
calis free -g
calis df -h /workspace /

bolum "GPU ve sürücü (sadece sorgu)"
calis nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm,pci.bus_id,vbios_version --format=csv
calis nvidia-smi -q -d COMPUTE,CLOCK,POWER
calis cat /proc/driver/nvidia/version

bolum "Sistem CUDA araçları"
calis bash -c 'ls -la /usr/local/ | grep -i cuda'
calis cat /usr/local/cuda/version.json
calis /usr/local/cuda/bin/nvcc --version
calis bash -c 'ls /usr/local/cuda*/lib64/ 2>/dev/null | head -100'

bolum "Python"
calis "$PY" --version
calis "$PY" -c "import sys; print(sys.executable); print(sys.version); print(sys.path)"
calis "$PY" -m pip --version
calis bash -c 'ls -la /usr/bin/python* /usr/local/bin/python* 2>/dev/null'
calis bash -c 'which -a python python3 pip pip3 2>/dev/null'
calis bash -c 'cat /etc/pip.conf ~/.pip/pip.conf ~/.config/pip/pip.conf 2>/dev/null'
calis "$PY" -m pip config list

bolum "Jupyter kernel'leri"
calis bash -c 'jupyter kernelspec list 2>/dev/null'

bolum "Ortam değişkenleri (gizli olanlar maskelendi)"
env | sort | sed -E 's/^([^=]*(TOKEN|KEY|SECRET|PASS|AUTH|CRED|COOKIE|SESSION)[^=]*)=.*/\1=<gizlendi>/I' >> "$OUT/00_ozet.txt"

bolum "Dinamik bağlayıcı"
calis bash -c 'cat /etc/ld.so.conf /etc/ld.so.conf.d/* 2>/dev/null'
calis bash -c 'ldconfig -p | grep -Ei "cublas|cudnn|cudart|nvrtc|nvjitlink|nccl|libcuda\." '

# ---- Python paketleri
"$PY" -m pip freeze --all            > "$OUT/pip_freeze_all.txt" 2>&1
"$PY" -m pip list -v                 > "$OUT/pip_list_v.txt" 2>&1
"$PY" -m pip inspect                 > "$OUT/pip_inspect.json" 2>/dev/null

# ---- Sistem paketleri
dpkg-query -W -f='${Package}=${Version}\t${Architecture}\n' > "$OUT/dpkg.txt" 2>&1
cat /etc/apt/sources.list /etc/apt/sources.list.d/* > "$OUT/apt_sources.txt" 2>/dev/null

# ---- torch'un yüklediği CUDA kütüphaneleri (GPU başlatmadan)
"$PY" - > "$OUT/torch_bilgi.txt" 2>&1 <<'EOF'
import os, glob, hashlib, subprocess
import torch
print('torch', torch.__version__, '| cuda', torch.version.cuda, '| cudnn', torch.backends.cudnn.version(),
      '| git', torch.version.git_version)
print('\n--- torch.__config__.show()\n' + torch.__config__.show())
lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
print('\n--- torch/lib içeriği'); print('\n'.join(sorted(os.listdir(lib))))
for so in ('libtorch_cuda.so', 'libc10_cuda.so'):
    p = os.path.join(lib, so)
    if os.path.exists(p):
        print(f'\n--- ldd {so} (hangi CUDA .so dosyaları bulunuyor)')
        print(subprocess.run(['ldd', p], capture_output=True, text=True).stdout)
print('\n--- sistemdeki bütün cuBLAS/cuDNN/cudart/nvrtc/nvjitlink kopyaları (sha256)')
adaylar = set()
for kok in ('/usr', '/opt', '/usr/local'):
    for desen in ('libcublas*.so*', 'libcudnn*.so*', 'libcudart*.so*', 'libnvrtc*.so*', 'libnvJitLink*.so*', 'libnccl*.so*'):
        adaylar.update(glob.glob(f'{kok}/**/{desen}', recursive=True))
for p in sorted(adaylar):
    if os.path.islink(p): print(f'{p} -> {os.readlink(p)}'); continue
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for parca in iter(lambda: f.read(1 << 20), b''): h.update(parca)
    print(f'{h.hexdigest()}  {os.path.getsize(p):>12}  {p}')
EOF

# ---- proje dosyaları ve ayarlar
mkdir -p "$OUT/proje"
for f in /workspace/requirements_merakli_runpod.txt /workspace/sft_kosu.py /workspace/hepsini_calistir.py \
         /workspace/plan.json /workspace/karisik_baslat.py /workspace/tamamla_vqg.py; do
  [ -f "$f" ] && cp "$f" "$OUT/proje/"
done
[ -d /workspace/ayarlar ] && cp -r /workspace/ayarlar "$OUT/proje/"
( cd "$OUT/proje" && sha256sum $(find . -type f | sort) > SHA256SUMS ) 2>/dev/null
find /content/drive/MyDrive/merakli_model/sft/runs -maxdepth 2 -name 'pip_freeze.txt' -exec sha256sum {} \; \
     > "$OUT/kosularin_pip_freeze_sha256.txt" 2>/dev/null

tar -czf /workspace/ortam_envanteri.tar.gz -C /workspace ortam_envanteri
echo "Tamam: /workspace/ortam_envanteri.tar.gz ($(du -h /workspace/ortam_envanteri.tar.gz | cut -f1))"
