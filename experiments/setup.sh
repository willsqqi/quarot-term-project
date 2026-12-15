#!/usr/bin/env bash
set -euo pipefail

# Run through experiments/run.sh setup from a Linux x86-64 GPU allocation.
[[ $(uname -sm) == "Linux x86_64" ]] || { echo 'Linux x86-64 required.' >&2; exit 1; }
nvidia-smi -L
: "${QUAROT_WORK:?Set a persistent work directory}"
rm -f "$QUAROT_WORK/.ready"
checkout="$QUAROT_WORK/QuaRot"
prefix="$QUAROT_WORK/env"
export MAMBA_ROOT_PREFIX="$QUAROT_WORK/mamba"
export MAX_JOBS="${MAX_JOBS:-2}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONHOME PYTHONPATH
ref=5008669b08c1f11f9b64d52d16fddd47ca754c5a
if [[ ! -e "$checkout/.git" ]]; then
    git clone --no-checkout https://github.com/spcl/QuaRot.git "$checkout"
fi
git -C "$checkout" checkout --detach "$ref"
git -C "$checkout" submodule update --init --recursive

if [[ ! -x "$prefix/bin/python" ]]; then
    mamba_bin=$(command -v micromamba || true)
    if [[ -z "$mamba_bin" ]]; then
        mamba_bin="$QUAROT_WORK/bin/micromamba"
        if [[ ! -x "$mamba_bin" ]]; then
            # Extract just the official binary. Rename the download only after extraction succeeds.
            mkdir -p "$QUAROT_WORK/bin"
            curl -fsSL --retry 3 https://micro.mamba.pm/api/micromamba/linux-64/2.0.5 |
                tar -xjO bin/micromamba > "$mamba_bin.tmp"
            chmod 755 "$mamba_bin.tmp"
            mv "$mamba_bin.tmp" "$mamba_bin"
        fi
    fi
    "$mamba_bin" create -y -p "$prefix" -c nvidia/label/cuda-12.1.1 -c conda-forge \
        python=3.11 pip=24 cuda-toolkit=12.1.1 gcc_linux-64=11 gxx_linux-64=11
fi
export PATH="$prefix/bin:$PATH" CUDA_HOME="$prefix" CUDACXX="$prefix/bin/nvcc"
export CC="$prefix/bin/x86_64-conda-linux-gnu-cc" CXX="$prefix/bin/x86_64-conda-linux-gnu-c++"
export CUDAHOSTCXX="$CXX"
export LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
python -m pip install 'setuptools==69.5.1' 'wheel==0.43.0' 'packaging==24.0' ninja==1.13.2 cmake==3.31.10 \
    psutil 'numpy==1.26.4'
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install 'transformers==4.38.0' 'sentencepiece==0.2.0' 'huggingface-hub==0.20.3' \
    'accelerate==0.27.2' 'pyarrow==15.0.2' 'protobuf==4.25.3' 'einops==0.7.0'
cd "$checkout"
python -m pip install --no-build-isolation -e third-party/fast-hadamard-transform
python -m pip install --no-build-isolation flash-attn==2.5.8
python setup.py build_ext --inplace
# QuaRot pins lm-evaluation-harness and the Hugging Face stack in its requirements.
python -m pip install -r requirements.txt pyarrow==15.0.2 peft==0.9.0 evaluate==0.4.1 \
    protobuf==4.25.3 pandas==2.3.3 numpy==1.26.4 tokenizers==0.15.2 sqlitedict==2.1.0
python -m pip check
PYTHONPATH="$checkout" python - <<'PY'
import torch, flash_attn, quarot, transformers
from lm_eval.models.huggingface import HFLM
assert torch.__version__.split("+")[0] == "2.2.1" and transformers.__version__ == "4.38.0"
assert torch.cuda.get_device_capability()[0] == 8
print("Study device:", torch.cuda.get_device_name(0))
from fast_hadamard_transform import hadamard_transform
assert torch.cuda.is_available() and torch.version.cuda == "12.1"
x = torch.ones((16, 64), device="cuda", dtype=torch.uint8)
assert torch.all(quarot.matmul(x, x) == 64).item()
h = hadamard_transform(torch.ones((1,128),device="cuda",dtype=torch.float16))
assert h.isfinite().all().item()
PY
python -m pip freeze > "$QUAROT_WORK/installed.txt"
touch "$QUAROT_WORK/.ready"
echo "Environment ready in $prefix"
