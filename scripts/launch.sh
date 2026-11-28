#!/usr/bin/env bash

set -euo pipefail

task="${1:?Expected train or eval}"
shift
case "${task}" in
    train) module=engine.controller; label=Training ;;
    eval) module=engine.evaluator; label=Evaluation ;;
    *) echo "Error: expected train or eval." >&2; exit 2 ;;
esac

usage() {
    echo "Usage: bash scripts/start_${task}.sh [--tmux|--no-tmux] <config.yaml>" >&2
}

launch_mode=tmux
case "${1:-}" in
    --tmux) shift ;;
    --no-tmux) launch_mode=foreground; shift ;;
    --help|-h) usage; exit 0 ;;
esac

if [[ $# -ne 1 ]]; then
    usage
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
project_root="$(cd -- "${script_dir}/.." && pwd -P)"
cd -- "${project_root}"
config_path="$1"

if [[ "${config_path}" != /* ]]; then
    config_path="${project_root}/${config_path}"
fi
config_path="$(cd -- "$(dirname -- "${config_path}")" && pwd -P)/$(basename -- "${config_path}")"

if [[ ! -f "${config_path}" || ! -r "${config_path}" ]]; then
    echo "Error: configuration is not readable: ${config_path}" >&2
    exit 1
fi
if [[ "${launch_mode}" == tmux ]] && ! command -v tmux >/dev/null 2>&1; then
    echo "Error: tmux is required for detached execution." >&2
    exit 1
fi

if [[ -n "${THINKING_SWITCHES_PYTHON:-}" ]]; then
    python_bin="${THINKING_SWITCHES_PYTHON}"
elif [[ -x "${project_root}/.venv/bin/python" ]]; then
    python_bin="${project_root}/.venv/bin/python"
else
    python_bin="$(command -v python)"
fi

if [[ ! -x "${python_bin}" ]]; then
    echo "Error: Python interpreter is not executable: ${python_bin}" >&2
    exit 1
fi
python_dir="$(cd -- "$(dirname -- "${python_bin}")" && pwd -P)"
python_bin="${python_dir}/$(basename -- "${python_bin}")"

swanlab_env_file=""
if [[ "${task}" == train ]]; then
    swanlab_env_file="${THINKING_SWITCHES_SWANLAB_ENV_FILE:-}"
fi
if [[ -n "${swanlab_env_file}" ]]; then
    if [[ ! -f "${swanlab_env_file}" || ! -r "${swanlab_env_file}" ]]; then
        echo "Error: SwanLab environment file is not readable: ${swanlab_env_file}" >&2
        exit 1
    fi
    swanlab_env_file="$(cd -- "$(dirname -- "${swanlab_env_file}")" && pwd -P)/$(basename -- "${swanlab_env_file}")"
fi

config_stem="$(basename -- "${config_path}")"
config_stem="${config_stem%.*}"
config_stem="${config_stem//[^[:alnum:]_-]/-}"
default_session="thinking-switches-${task}-${config_stem}-$(date +%Y%m%d-%H%M%S)-$$"
session_name="${THINKING_SWITCHES_TMUX_SESSION:-${default_session}}"
session_name="${session_name//./_}"

if [[ ! "${session_name}" =~ ^[[:alnum:]_.-]+$ ]]; then
    echo "Error: THINKING_SWITCHES_TMUX_SESSION contains unsupported characters: ${session_name}" >&2
    exit 1
fi
if [[ "${launch_mode}" == tmux ]] && tmux has-session -t "=${session_name}" 2>/dev/null; then
    echo "Error: tmux session already exists: ${session_name}" >&2
    exit 1
fi

log_dir="$("${python_bin}" -B -c 'import sys; from pathlib import Path; from utils.config import ROOT, load_merged_config; run = load_merged_config(sys.argv[1])["run"]; output = run["output_dir"] if sys.argv[2] == "eval" else run["storage"]["output_root"]; print((ROOT / Path(output).expanduser()).resolve() / ".logs")' "${config_path}" "${task}")"
mkdir -p -- "${log_dir}"
log_path="${log_dir}/${session_name}.log"
if [[ "${log_path}" != /* ]]; then
    echo "Error: log must use an absolute path: ${log_path}" >&2
    exit 1
fi
log_path="$(realpath -m -- "${log_path}")"
mkdir -p -- "$(dirname -- "${log_path}")"
status_path="${log_dir}/${session_name}.status"
rm -f -- "${status_path}"

cache_root="${log_dir%/.logs}/.cache"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR-${cache_root}/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR-${cache_root}/inductor}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR-${cache_root}/torch_extensions}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT-${cache_root}/vllm}"
export HF_HOME="${HF_HOME-${cache_root}/huggingface}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH-${cache_root}/cuda}"
export TORCH_HOME="${TORCH_HOME-${cache_root}/torch}"
for cache_variable in TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR \
    VLLM_CACHE_ROOT HF_HOME CUDA_CACHE_PATH TORCH_HOME; do
    cache_path="${!cache_variable}"
    if [[ -n "${cache_path}" ]]; then
        mkdir -p -- "${cache_path}"
    fi
done

runtime_variables=(
    CONDA_PREFIX CUDA_HOME CUDA_PATH LD_LIBRARY_PATH TORCH_EXTENSIONS_DIR SWANLAB_RUN_ID PYTHONDONTWRITEBYTECODE
    TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR HF_HOME VLLM_CACHE_ROOT
    CUDA_CACHE_PATH TORCH_HOME THINKING_SWITCHES_MODEL_PATH
)
training_environment=(env)
if [[ "${task}" == eval ]]; then
    training_environment+=(-u SWANLAB_API_KEY)
fi
for runtime_variable in "${runtime_variables[@]}"; do
    if [[ ! -v "${runtime_variable}" ]]; then
        training_environment+=(-u "${runtime_variable}")
    fi
done
training_environment+=(
    PYTHONUNBUFFERED=1
    "PATH=${python_dir}:${PATH}"
    "OMP_NUM_THREADS=${OMP_NUM_THREADS-4}"
    "MKL_NUM_THREADS=${MKL_NUM_THREADS-4}"
    "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS-4}"
    "MAX_JOBS=${MAX_JOBS-4}"
    "TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS-2}"
)
for environment_variable in "${runtime_variables[@]}"; do
    if [[ -v "${environment_variable}" ]]; then
        training_environment+=("${environment_variable}=${!environment_variable}")
    fi
done
if [[ "${launch_mode}" == foreground ]]; then
    set +x
    if [[ -n "${swanlab_env_file}" ]]; then
        set -a
        if ! source "${swanlab_env_file}" >/dev/null 2>&1; then
            set +x
            echo "Error: could not load SwanLab environment file." >&2
            exit 1
        fi
        set +x
        set +a
    fi
    echo "${label} running in foreground (no tmux)."
    echo "Log: ${log_path}"
    cd -- "${project_root}"
    exec > >(tee -a "${log_path}") 2>&1
    exec "${training_environment[@]}" "${python_bin}" -m "${module}" --config "${config_path}"
fi
printf -v python_command '%q ' \
    "${training_environment[@]}" \
    "${python_bin}" -m "${module}" \
    --config "${config_path}"
python_command="${python_command% }"
printf -v quoted_log '%q' "${log_path}"
printf -v quoted_status '%q' "${status_path}"
swanlab_setup=""
if [[ -n "${swanlab_env_file}" ]]; then
    printf -v quoted_swanlab_env '%q' "${swanlab_env_file}"
    swanlab_setup="set -a; if ! source ${quoted_swanlab_env} >/dev/null 2>&1; then set +x; echo 'Error: could not load SwanLab environment file.' >&2; exit 1; fi; set +x; set +a; "
fi
tmux_script="set +x; set -o pipefail; ${swanlab_setup}${python_command} 2>&1 | tee -a ${quoted_log}; status=\${PIPESTATUS[0]}; printf '%s\\n' \"\${status}\" > ${quoted_status}; exit \"\${status}\""
printf -v quoted_tmux_script '%q' "${tmux_script}"

tmux new-session -d -s "${session_name}" -c "${project_root}" "bash -lc ${quoted_tmux_script}"

echo "${label} started in tmux session: ${session_name}"
echo "Log: ${log_path}"
echo "Status file: ${status_path}"
echo "Attach with: tmux attach -t ${session_name}"
