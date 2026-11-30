#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export UV_PROJECT_ENVIRONMENT="${script_dir}/.venv"
exec uv run --locked --project "${script_dir}" "${script_dir}/pegasus/submit.py" "$@"
