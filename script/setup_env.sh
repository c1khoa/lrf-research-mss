# Set up the conda env for this project with poetry, then leave it ACTIVATED in your shell.
#
# Run with `source` (zsh or bash; macOS / Linux / Windows Git Bash), from anywhere:
#   source script/setup_env.sh                     # env "lrf-env", core + dev
#   source script/setup_env.sh --baselines         # + openunmix, demucs, asteroid
#   source script/setup_env.sh --check             # only show what is missing, install nothing
#   source script/setup_env.sh --name lrf2 --python 3.12
#
# - env does not exist -> create it (python --python) and install every dependency
# - env exists         -> compare it with poetry.lock and install only what is missing / wrong version
#                         (extra packages already in the env are left alone)
#
# torch is NOT installed by conda: poetry installs the version pinned in pyproject.toml
# (macOS Intel 2.2.2, macOS arm64 2.6.0, Windows/Linux 2.6.0+cu124).
# (`bash script/setup_env.sh` also installs, but cannot activate the env in your terminal.)

_lrf_setup() {
  local ENV_NAME=lrf-env PY_VER=3.11 CHECK_ONLY=0 SCRIPT ROOT SH
  local -a EXTRA
  EXTRA=()

  while [ $# -gt 0 ]; do
    case "$1" in
      --name)      ENV_NAME="$2"; shift 2 ;;
      --python)    PY_VER="$2"; shift 2 ;;
      --baselines) EXTRA+=(--with baselines); shift ;;
      --check)     CHECK_ONLY=1; shift ;;
      -h|--help)   echo "usage: source script/setup_env.sh [--name ENV] [--python 3.11] [--baselines] [--check]"; return 0 ;;
      *) echo "Unknown option: $1 (see --help)"; return 1 ;;
    esac
  done

  if [ "$ENV_NAME" = "base" ]; then
    echo "Do not use the conda base env (poetry ignores it and creates .venv instead)."; return 1
  fi

  # project root = parent of this script's folder
  if [ -n "${ZSH_VERSION:-}" ]; then SH=zsh; SCRIPT="$_LRF_SCRIPT"; else SH=bash; SCRIPT="${BASH_SOURCE[0]}"; fi
  ROOT="$(cd "$(dirname "$SCRIPT")/.." && pwd)" || return 1
  cd "$ROOT" || return 1

  # --- conda -------------------------------------------------------------
  if ! command -v conda >/dev/null 2>&1; then
    local d
    for d in "${CONDA_EXE:+$(dirname "$(dirname "$CONDA_EXE")")}" "$HOME/miniconda3" "$HOME/anaconda3" \
             "$HOME/miniforge3" "$HOME/mambaforge" "/opt/conda"; do
      [ -n "$d" ] && [ -f "$d/etc/profile.d/conda.sh" ] && . "$d/etc/profile.d/conda.sh" && break
    done
  fi
  command -v conda >/dev/null 2>&1 || { echo "conda not found. Install Miniconda first."; return 1; }
  eval "$(conda shell.$SH hook)" || return 1

  if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo ">> conda env '$ENV_NAME' exists -> comparing with poetry.lock"
    conda activate "$ENV_NAME" || return 1
    python -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 12)))' || {
      echo "!! $ENV_NAME has Python $(python -V 2>&1 | cut -d' ' -f2); this project needs 3.10-3.12."
      echo "   Use another name (--name) or remove it: conda env remove -n $ENV_NAME"
      return 1
    }
  else
    if [ "$CHECK_ONLY" = 1 ]; then echo "conda env '$ENV_NAME' does not exist."; return 1; fi
    echo ">> creating conda env '$ENV_NAME' (python $PY_VER)"
    conda create -n "$ENV_NAME" "python=$PY_VER" -y || return 1
    conda activate "$ENV_NAME" || return 1
  fi

  # --- poetry (lives inside the env, so nothing global is needed) ---------
  if ! python -m poetry --version >/dev/null 2>&1; then
    if [ "$CHECK_ONLY" = 1 ]; then echo "poetry is not installed in '$ENV_NAME' (everything is missing)."; return 0; fi
    echo ">> installing poetry into '$ENV_NAME'"
    python -m pip install --timeout 600 --retries 10 "poetry>=2.0" || return 1
  fi

  local POETRY_ENV
  POETRY_ENV="$(python -m poetry env info --path 2>/dev/null)"
  if [ "$(cd "$POETRY_ENV" 2>/dev/null && pwd -P)" != "$(cd "$CONDA_PREFIX" && pwd -P)" ]; then
    echo "!! poetry points at '$POETRY_ENV', not the conda env '$CONDA_PREFIX'."
    echo "   fix: python -m poetry env remove --all, then source this script again"
    return 1
  fi

  # --- compare: what poetry would add / change ----------------------------
  local PLAN TODO
  PLAN="$(python -m poetry install --dry-run --no-ansi "${EXTRA[@]}" 2>&1)" || { echo "$PLAN"; return 1; }
  TODO="$(printf '%s\n' "$PLAN" | grep -E '^\s*- (Installing|Updating|Downgrading)' | grep -v 'Skipped')"
  if [ -z "$TODO" ]; then
    echo ">> '$ENV_NAME' already matches poetry.lock, nothing to install"
  else
    echo ">> missing / different in '$ENV_NAME' ($(printf '%s\n' "$TODO" | wc -l | tr -d ' ') packages):"
    printf '%s\n' "$TODO"
    if [ "$CHECK_ONLY" = 0 ]; then
      # torch/scipy wheels are large: poetry's defaults (15 s timeout, parallel downloads) fail on slow networks
      POETRY_REQUESTS_TIMEOUT="${POETRY_REQUESTS_TIMEOUT:-600}" \
      POETRY_INSTALLER_MAX_WORKERS="${POETRY_INSTALLER_MAX_WORKERS:-1}" \
        python -m poetry install --no-ansi "${EXTRA[@]}" || {
          echo "!! poetry install failed (network?). Just source this script again: finished packages are kept."
          return 1
        }
    fi
  fi
  [ "$CHECK_ONLY" = 1 ] && return 0

  # --- check ---------------------------------------------------------------
  python - <<'EOF' || return 1
import torch, torchaudio, numpy, soundfile, museval
print(f"torch {torch.__version__} | torchaudio {torchaudio.__version__} | numpy {numpy.__version__}")
print("CUDA:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not available")
EOF
  echo ">> ready. Check the data loader: python -m pytest tests -q   (needs data/musdb18hq)"
}

# zsh: path of the sourced file must be read at top level, outside the function
[ -n "${ZSH_VERSION:-}" ] && eval '_LRF_SCRIPT="${(%):-%x}"'

_LRF_START="$PWD"
_lrf_setup "$@"
_LRF_RC=$?
cd "$_LRF_START"

if [ -n "${ZSH_VERSION:-}" ]; then
  case "$ZSH_EVAL_CONTEXT" in *:file*) _LRF_SOURCED=1 ;; *) _LRF_SOURCED=0 ;; esac
else
  [ "${BASH_SOURCE[0]}" != "$0" ] && _LRF_SOURCED=1 || _LRF_SOURCED=0
fi
if [ "$_LRF_RC" = 0 ]; then
  if [ "$_LRF_SOURCED" = 1 ]; then
    echo ">> active env: ${CONDA_DEFAULT_ENV:-?}"
  else
    echo ">> run with 'source script/setup_env.sh' to stay in the env, or: conda activate <env>"
  fi
fi

unset -f _lrf_setup
unset _LRF_SCRIPT _LRF_START _LRF_SOURCED _LRF_RC
