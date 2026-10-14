#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: submit_slurm_job.sh --host HOST --remote-path PATH --command COMMAND [options]

Create a unique Slurm script beneath REMOTE_PATH/.agent-slurm and optionally submit it.

Required:
  --host HOST             SSH host for the cluster submit node.
  --remote-path PATH      Remote project directory to submit from.
  --command COMMAND       Shell command to run inside the Slurm job.

Options:
  --job-name NAME         Safe Slurm job name. Default: agent-job.
  --slurm-flag FLAG       Raw single-line #SBATCH flag. Repeatable.
  --prelude COMMAND       Shell command inserted before --command. Repeatable.
  --ssh-option OPTION     Extra ssh option. Repeatable.
  --script-name NAME      Safe remote script basename. Default: unique generated name.
  --max-queued-jobs N     Refuse when squeue --me has N or more jobs. Default: 4; 0 disables.
  --no-submit             Write the remote script but do not run sbatch.
  --help                  Show this help.
EOF
}

host=""
remote_path=""
job_command=""
job_name="agent-job"
script_name=""
submit=1
max_queued_jobs=4
slurm_flags=()
preludes=()
ssh_options=()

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
    --command)
      job_command="${2:?--command requires a value}"
      shift 2
      ;;
    --job-name)
      job_name="${2:?--job-name requires a value}"
      shift 2
      ;;
    --slurm-flag)
      slurm_flags+=("${2:?--slurm-flag requires a value}")
      shift 2
      ;;
    --prelude)
      preludes+=("${2:?--prelude requires a value}")
      shift 2
      ;;
    --ssh-option)
      ssh_options+=("-o" "${2:?--ssh-option requires a value}")
      shift 2
      ;;
    --script-name)
      script_name="${2:?--script-name requires a value}"
      shift 2
      ;;
    --max-queued-jobs)
      max_queued_jobs="${2:?--max-queued-jobs requires a value}"
      if ! [[ "$max_queued_jobs" =~ ^[0-9]+$ ]]; then
        echo "--max-queued-jobs must be a non-negative integer." >&2
        exit 2
      fi
      shift 2
      ;;
    --no-submit)
      submit=0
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

if [[ -z "$host" || -z "$remote_path" || -z "$job_command" ]]; then
  usage >&2
  exit 2
fi

if [[ "$host" == -* || "$host" =~ [[:space:][:cntrl:]] ]]; then
  echo "--host must be an SSH hostname or alias without whitespace or a leading hyphen." >&2
  exit 2
fi

if ! [[ "$job_name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$ ]]; then
  echo "--job-name must use 1-128 letters, digits, dots, underscores, or hyphens and start alphanumeric." >&2
  exit 2
fi

if [[ "${#slurm_flags[@]}" -gt 0 ]]; then
  for flag in "${slurm_flags[@]}"; do
    if [[ "$flag" == *$'\n'* || "$flag" == *$'\r'* ]]; then
      echo "--slurm-flag values must be single-line." >&2
      exit 2
    fi
  done
fi

if [[ -z "$script_name" ]]; then
  script_name="${job_name}-$(date -u +%Y%m%dT%H%M%SZ)-$$.sbatch"
elif ! [[ "$script_name" =~ ^[A-Za-z0-9_.-]{1,255}$ ]] || [[ "$script_name" == "." || "$script_name" == ".." ]]; then
  echo "--script-name must be a safe basename using letters, digits, dots, underscores, or hyphens." >&2
  exit 2
fi

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "$1 is required." >&2
    exit 1
  fi
}

require_command ssh

tmp_script="$(mktemp)"
cleanup() {
  rm -f "$tmp_script"
}
trap cleanup EXIT

{
  printf '#!/usr/bin/env bash\n'
  printf '#SBATCH --job-name=%s\n' "$job_name"
  if [[ "${#slurm_flags[@]}" -gt 0 ]]; then
    for flag in "${slurm_flags[@]}"; do
      printf '#SBATCH %s\n' "$flag"
    done
  fi
  printf '\nset -euo pipefail\n'
  printf 'cd %q\n' "$remote_path"
  if [[ "${#preludes[@]}" -gt 0 ]]; then
    for prelude in "${preludes[@]}"; do
      printf '%s\n' "$prelude"
    done
  fi
  printf '%s\n' "$job_command"
} >"$tmp_script"

remote_script_dir="$remote_path/.agent-slurm"
remote_script="$remote_script_dir/$script_name"
printf -v quoted_remote_path '%q' "$remote_path"
printf -v quoted_script_dir '%q' "$remote_script_dir"
printf -v quoted_remote_script '%q' "$remote_script"

ssh_args=(ssh)
if [[ "${#ssh_options[@]}" -gt 0 ]]; then
  ssh_args+=("${ssh_options[@]}")
fi

"${ssh_args[@]}" "$host" \
  "mkdir -p $quoted_remote_path $quoted_script_dir && cat > $quoted_remote_script" <"$tmp_script"

if [[ "$submit" -eq 1 ]]; then
  if [[ "$max_queued_jobs" -gt 0 ]]; then
    queued_jobs="$(
      "${ssh_args[@]}" "$host" \
        "squeue --me --noheader 2>/dev/null | wc -l | tr -d '[:space:]'"
    )"
    if [[ -z "$queued_jobs" || ! "$queued_jobs" =~ ^[0-9]+$ ]]; then
      echo "Could not determine active Slurm job count before submission." >&2
      exit 1
    fi
    if [[ "$queued_jobs" -ge "$max_queued_jobs" ]]; then
      echo "Refusing to submit: squeue --me reports $queued_jobs jobs, limit is $max_queued_jobs." >&2
      exit 1
    fi
  fi
  "${ssh_args[@]}" "$host" "cd $quoted_remote_path && sbatch $quoted_remote_script"
else
  printf 'Wrote remote Slurm script: %s:%s\n' "$host" "$remote_script"
fi
