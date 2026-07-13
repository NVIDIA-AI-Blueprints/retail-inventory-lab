#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: sync_to_cluster.sh --host HOST --remote-path PATH [options]

Push a local working tree to an HPC login/data-mover/VSCode node with rsync.

Required:
  --host HOST             SSH host for the cluster transfer node.
  --remote-path PATH      Remote directory to synchronize into.

Options:
  --source PATH           Local source directory. Default: current directory.
  --ssh-option OPTION     Extra ssh option. May be repeated.
  --exclude PATTERN       Extra rsync exclude pattern. May be repeated.
  --delete                Delete remote files absent locally.
  --dry-run               Show what would transfer without changing remote files.
  --help                  Show this help.
EOF
}

host=""
remote_path=""
source_path="."
delete_flag=()
dry_run_flag=()
ssh_options=()
extra_excludes=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      host="${2:?--host requires a value}"
      shift 2
      ;;
    --remote-path)
      remote_path="${2:?--remote-path requires a value}"
      shift 2
      ;;
    --source)
      source_path="${2:?--source requires a value}"
      shift 2
      ;;
    --ssh-option)
      ssh_options+=("-o" "${2:?--ssh-option requires a value}")
      shift 2
      ;;
    --exclude)
      extra_excludes+=("--exclude" "${2:?--exclude requires a value}")
      shift 2
      ;;
    --delete)
      delete_flag=("--delete")
      shift
      ;;
    --dry-run)
      dry_run_flag=("--dry-run" "--itemize-changes")
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$host" || -z "$remote_path" ]]; then
  usage >&2
  exit 2
fi

if [[ ! -d "$source_path" ]]; then
  echo "Source path is not a directory: $source_path" >&2
  exit 1
fi

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "$1 is required." >&2
    exit 1
  fi
}

require_command rsync
require_command ssh

ssh "${ssh_options[@]}" "$host" "mkdir -p $(printf '%q' "$remote_path")"

rsync -az \
  "${dry_run_flag[@]}" \
  "${delete_flag[@]}" \
  --exclude ".git" \
  --exclude ".venv" \
  --exclude "venv" \
  --exclude "__pycache__" \
  --exclude ".pytest_cache" \
  --exclude ".mypy_cache" \
  --exclude ".ruff_cache" \
  --exclude ".ipynb_checkpoints" \
  --exclude "node_modules" \
  --exclude "dist" \
  --exclude "build" \
  --exclude "runs" \
  --exclude "outputs" \
  "${extra_excludes[@]}" \
  -e "ssh ${ssh_options[*]}" \
  "$source_path"/ \
  "$host:$remote_path"/
