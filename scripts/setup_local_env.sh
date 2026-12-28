#!/bin/bash
# Create the environment that pipeline/profiles/local runs in: every package
# the data, train, infer and plots projects need, at the versions in uv.lock,
# except that torch is a ROCm build of the locked version.
#
# Usage: scripts/setup_local_env.sh ENV_DIR [TORCH_SITE_PACKAGES]
#   ENV_DIR              where to create the environment (about 1.3 GB)
#   TORCH_SITE_PACKAGES  site-packages of an existing Python 3.12 environment
#                        with a ROCm torch and torchaudio to use, rather than
#                        installing another copy (about 13 GB). That
#                        environment then has to stay in place.
set -euo pipefail
ENV_DIR=$(realpath -m "$1")
TORCH_SITE=${2:-}
cd "$(dirname "$0")/.."

reqs=$(mktemp)
trap 'rm -f "$reqs"' EXIT
export_project() {
    uv export --quiet --frozen --no-dev --no-emit-workspace --no-hashes \
        --no-annotate --no-header --package "$@"
}
{
    export_project data --extra cpu
    export_project train
    export_project infer
    export_project plots
} | grep -vE '^(torch|torchaudio|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+)==' |
    sort -u > "$reqs"

uv venv --python 3.12 "$ENV_DIR"
install() { uv pip install --python "$ENV_DIR/bin/python" --no-deps "$@"; }
install -r "$reqs"
editable=()
for package in projects/{data,train,infer,plots} libs/* .; do
    [ -f "$package/pyproject.toml" ] && editable+=(-e "$package")
done
install "${editable[@]}"

if [ -n "$TORCH_SITE" ]; then
    # .pth directories come after the environment's own packages, so only
    # what's missing here (torch and its libraries) is found there
    realpath -e "$TORCH_SITE" > \
        "$ENV_DIR/lib/python3.12/site-packages/zz_rocm_torch.pth"
else
    install --index-url https://download.pytorch.org/whl/rocm7.0 \
        torch==2.10.0 torchaudio==2.10.0 triton-rocm
fi

"$ENV_DIR/bin/python" -c "
import torch, torchaudio
assert torch.__version__.startswith('2.10.0'), torch.__version__
print('torch', torch.__version__, '| GPU visible:', torch.cuda.is_available())"
