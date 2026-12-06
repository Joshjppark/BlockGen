#!/usr/bin/env bash
# Everything on the server, in order, then REPORT.md + results_bundle.tar.gz:
#
#   env          check the existing .venv (installs missing non-PyTorch packages) and the GPU
#   data         download + build data/processed from Dream-Cubed Human (pinned revision)
#   original     the midterm checkpoint vae_last.pt: exact checks against the midterm, then the full evaluation
#   experiments  train + evaluate every run in configs/experiments.json (baseline retrain, ablations, variants)
#   report       REPORT.md + results_bundle.tar.gz
#
#   ./run_pipeline.sh               # all stages
#   ./run_pipeline.sh original      # one stage
#   JOBS=2 ./run_pipeline.sh experiments          # runs trained at the same time (default 3)
#   ONLY=baseline,vampprior ./run_pipeline.sh experiments
#
# Every stage resumes / skips finished work, so just rerun after an interruption. Run inside tmux.
set -uo pipefail
cd "$(dirname "$0")"
VENV=${VENV:-.venv}
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "!!! $VENV/bin/activate not found under $(pwd)." >&2
    echo "    Create it here: uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt" >&2
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
# torch's CUDA wheels ship their own libs (NCCL, cuDNN, ...) under site-packages/nvidia. Put them first, so an
# older copy on the container's LD_LIBRARY_PATH (e.g. /opt/conda/lib) is not loaded instead
# ("undefined symbol: ncclCommResume").
NV_LIBS=$(python -c 'import glob, os, sysconfig
sp = sysconfig.get_paths()["purelib"]
print(":".join(sorted({os.path.dirname(f) for f in glob.glob(os.path.join(sp, "nvidia", "**", "lib*.so*"), recursive=True)})))' 2>/dev/null)
[[ -n "$NV_LIBS" ]] && export LD_LIBRARY_PATH="$NV_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'import sys; print("python:", sys.executable)'
python -c 'import torch; print("torch: ", torch.__version__, "CUDA", torch.version.cuda, "from", torch.__file__)' 2>&1 \
    || echo "torch:  not importable"
JOBS=${JOBS:-3}
ONLY=${ONLY:-}
STAGE=${1:-all}
case "$STAGE" in
    env|data|original|experiments|report|all) ;;
    *) echo "unknown stage '$STAGE' (env | data | original | experiments | report | all)" >&2; exit 1 ;;
esac
mkdir -p logs
want() { [[ "$STAGE" == all || "$STAGE" == "$1" ]]; }
FAILED=()

run() {   # run <log-name> <python module and args...>
    local name=$1; shift
    echo "=== ${name} ($(date '+%F %T')) ==="
    python -u -m "$@" 2>&1 | tee "logs/${name}.log"
    local code=${PIPESTATUS[0]}
    if [[ $code -ne 0 ]]; then
        echo "!!! ${name} exited with code ${code} (logs/${name}.log)"
        FAILED+=("${name}")
    fi
    return "$code"
}

if want env; then
    echo "=== dependencies ($(date '+%F %T')) ==="
    # uv-made venvs have no pip: use uv when it is there. torch is pinned in requirements.txt, so this is a no-op
    # once the venv is built.
    if command -v uv >/dev/null 2>&1; then PIP=(uv pip install -q --python "$(command -v python)")
    else PIP=(python -m pip install -q); fi
    "${PIP[@]}" -r requirements.txt 2>&1 | tee logs/pip.log
    python -c "import umap" 2>/dev/null || "${PIP[@]}" umap-learn 2>&1 | tee -a logs/pip.log \
        || echo "warning: umap-learn could not be installed; the UMAP figure will be skipped"
    run check_env blockgen.check_env || echo "(continuing; see the FAIL lines above)"
fi

if want data; then
    run prepare_data blockgen.prepare_data
    if [[ ! -f data/processed/vocab.json ]]; then
        echo "!!! no processed data; stopping (later stages need it)"
        python -m blockgen.report
        exit 1
    fi
fi

if want original || want experiments; then   # both need a working GPU: stop here instead of failing 11 times
    echo "=== GPU check ($(date '+%F %T')) ==="
    if ! python -W ignore -c 'import sys; from blockgen.utils import cuda_problem; p = cuda_problem(); print(p or "ok"); sys.exit(p is not None)' \
            2>&1 | tee logs/gpu_check.log; then   # pipefail: python's exit code decides
        echo "!!! the GPU is not usable from this Python; skipping original and experiments (logs/gpu_check.log)"
        FAILED+=("gpu_check")
        python -u -m blockgen.report 2>&1 | tee logs/report.log
        exit 1
    fi
fi

if want original; then
    run reproduce_midterm blockgen.reproduce_midterm --config configs/midterm_original.json
    run evaluate_original blockgen.evaluate --config configs/midterm_original.json --skip-done
fi

if want experiments; then
    ONLY_ARGS=()
    [[ -n "$ONLY" ]] && ONLY_ARGS=(--only "$ONLY")
    run experiments blockgen.experiments --jobs "$JOBS" ${ONLY_ARGS[@]+"${ONLY_ARGS[@]}"}
fi

python -u -m blockgen.report 2>&1 | tee logs/report.log
echo "=== finished ${STAGE} ($(date '+%F %T')) ==="
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "stages with errors: ${FAILED[*]} (details in REPORT.md section 10)"
fi
echo "send back: results_bundle.tar.gz (REPORT.md + figures + JSON)"
