#!/usr/bin/env bash
# Meraklı Model sabit ortamı (merakli_ortam_2026-12-01): requirements_tam.txt'deki 206 paketi, python_surumu.txt'deki
# Python'la, ayrı bir venv'e kurar ve birebir doğrular. Colab'da da RunPod'da da AYNI betik kullanılır;
# makinenin kendi Python'una ve paketlerine dokunmaz. Ayrıntı: BENIOKU.md
# Venv'i HER ZAMAN $VENV/bin/merakli-python ile çalıştır: Colab'ın LD_LIBRARY_PATH'inden yalnızca GPU
# sürücüsünün klasörünü bırakır; böylece torch, Colab'ın sistemdeki CUDA/NCCL kütüphanelerini değil
# venv'deki pip kütüphanelerini (RunPod'dakilerle aynı) yükler.
# Kullanım: bash kur_ortam.sh            (venv: /content/merakli_venv)
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
VENV="${MERAKLI_VENV:-/content/merakli_venv}"     # RunPod: MERAKLI_VENV=/workspace/merakli_venv
PYV="$(cat "$D/python_surumu.txt")"
TEMEL="$(dirname "$VENV")"
export UV_PYTHON_INSTALL_DIR="$TEMEL/uv_python" UV_CACHE_DIR="$TEMEL/uv_cache"
REQ="$D/requirements_tam.txt"
liste() { grep -vE '^\s*(#|$)' "$REQ"; }   # yorum ve boş satırlar hariç
unset UV_SYSTEM_PYTHON UV_PYTHON 2>/dev/null || true

sarmalayici_yaz() {
cat > "$VENV/bin/merakli-python" <<'SARMA'
#!/usr/bin/env bash
# LD_LIBRARY_PATH'ten yalnızca libcuda.so (GPU sürücüsü) içeren klasörleri bırak
orijinal="${LD_LIBRARY_PATH:-}"; yeni=""
IFS=: read -ra KL <<< "$orijinal"
for k in "${KL[@]}"; do
    [ -n "$k" ] && compgen -G "$k/libcuda.so*" >/dev/null && yeni="${yeni:+$yeni:}$k"
done
export MERAKLI_LD_ORIJINAL="$orijinal" LD_LIBRARY_PATH="$yeni"
exec "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/python" "$@"
SARMA
chmod +x "$VENV/bin/merakli-python"
}

if [ -x "$VENV/bin/python" ]; then
    sarmalayici_yaz
    if "$VENV/bin/merakli-python" "$D/dogrula_venv.py" >/dev/null 2>&1; then
        echo "✓ Ortam zaten kurulu ve doğrulandı: $VENV"; "$VENV/bin/merakli-python" "$D/dogrula_venv.py" | head -1; exit 0
    fi
fi

echo "== 1/4 uv (sabit sürüm)"
python3 -m pip install -q "uv==$(cat "$D/uv_surumu.txt")"

echo "== 2/4 Python $PYV (Colab'ın Python'undan bağımsız, python-build-standalone)"
uv python install "$PYV"
rm -rf "$VENV"
uv venv --python "$PYV" --python-preference only-managed "$VENV"

echo "== 3/4 Paketler (--no-deps: yalnızca listedeki tam sürümler)"
# torch ve torchvision yalnızca PyTorch'un cu130 deposundan; diğer her şey yalnızca PyPI'dan.
# SIRA ÖNEMLİ: nvidia-*-cu12 ile cu13 paketlerinin bazıları AYNI klasöre aynı adlı dosya yazar
# (ör. nvidia/cudnn/lib/libcudnn.so.9). RunPod'da önce şablonun cu12'leri, sonra torch 2.14'ün cu13'leri
# kurulmuştu, yani cu13 dosyaları üstteydi. Aynısı: önce cu12'ler, SONRA diğer her şey.
# (Tek komutta uv paralel kurar ve hangisinin üstte kalacağı rastgele olur.)
liste | grep -E '^(torch|torchvision)==' > /tmp/merakli_torch.txt
liste | grep -E '^nvidia-[a-z0-9-]+-cu12==' > /tmp/merakli_cu12.txt
liste | grep -vE '^(torch|torchvision)==|^nvidia-[a-z0-9-]+-cu12==' > /tmp/merakli_pypi.txt
uv pip install --python "$VENV/bin/python" --no-deps \
    --index-url https://pypi.org/simple -r /tmp/merakli_cu12.txt
uv pip install --python "$VENV/bin/python" --no-deps \
    --index-url https://download.pytorch.org/whl/cu130 -r /tmp/merakli_torch.txt
uv pip install --python "$VENV/bin/python" --no-deps \
    --index-url https://pypi.org/simple -r /tmp/merakli_pypi.txt
sarmalayici_yaz

echo "== 4/4 Doğrulama"
"$VENV/bin/merakli-python" "$D/dogrula_venv.py"
