#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: sync_to_cluster.sh --host HOST --remote-path PATH [options]

Push a local working tree to an HPC transfer or submit host with rsync.

Required:
  --host HOST             SSH host for the cluster.
  --remote-path PATH      Remote directory to synchronize into.

Options:
  --source PATH           Local source directory. Default: current directory.
  --ssh-option OPTION     Extra ssh option. May be repeated.
  --exclude PATTERN       Extra rsync exclude pattern. May be repeated.
  --delete                Delete remote files absent locally.
  --confirm-delete        Confirm the destructive effect of --delete.
  --dry-run               Show itemized changes without transferring files.
  --help                  Show this help.
EOF
}

host=""
remote_path=""
source_path="."
delete_requested=0
delete_confirmed=0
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
      delete_requested=1
      shift
      ;;
    --confirm-delete)
      delete_confirmed=1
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

if [[ "$host" == -* || "$host" =~ [[:space:][:cntrl:]] ]]; then
  echo "--host must be an SSH hostname or alias without whitespace or a leading hyphen." >&2
  exit 2
fi

if [[ ! -d "$source_path" ]]; then
  echo "Source path is not a directory: $source_path" >&2
  exit 1
fi

if [[ "$delete_requested" -eq 1 && "$delete_confirmed" -ne 1 ]]; then
  echo "--delete is destructive and requires --confirm-delete." >&2
  exit 2
fi

if [[ "$delete_confirmed" -eq 1 && "$delete_requested" -ne 1 ]]; then
  echo "--confirm-delete may only be used with --delete." >&2
  exit 2
fi

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "$1 is required." >&2
    exit 1
  fi
}

require_command rsync
require_command ssh

printf -v quoted_remote_path '%q' "$remote_path"
ssh_args=(ssh)
if [[ "${#ssh_options[@]}" -gt 0 ]]; then
  ssh_args+=("${ssh_options[@]}")
fi
"${ssh_args[@]}" "$host" "mkdir -p $quoted_remote_path"

ssh_command="ssh"
if [[ "${#ssh_options[@]}" -gt 0 ]]; then
  for option in "${ssh_options[@]}"; do
    printf -v quoted_option '%q' "$option"
    ssh_command+=" $quoted_option"
  done
fi

rsync_args=(-az)
if [[ "${#dry_run_flag[@]}" -gt 0 ]]; then
  rsync_args+=("${dry_run_flag[@]}")
fi
if [[ "$delete_requested" -eq 1 ]]; then
  rsync_args+=("--delete")
fi
rsync_args+=(
  --exclude ".git"
  --exclude ".arena"
  --exclude ".venv"
  --exclude "venv"
  --exclude "__pycache__"
  --exclude ".pytest_cache"
  --exclude ".mypy_cache"
  --exclude ".ruff_cache"
  --exclude ".ipynb_checkpoints"
  --exclude "node_modules"
  --exclude "dist"
  --exclude "build"
  --exclude "runs"
  --exclude "outputs"
  --exclude ".agent-slurm"
  --include ".env.example"
  --exclude ".env"
  --exclude ".env.*"
  --exclude ".envrc"
)
if [[ "${#extra_excludes[@]}" -gt 0 ]]; then
  rsync_args+=("${extra_excludes[@]}")
fi
rsync_args+=(
  -e "$ssh_command"
  "$source_path"/
  "$host:$quoted_remote_path"/
)
rsync "${rsync_args[@]}"
