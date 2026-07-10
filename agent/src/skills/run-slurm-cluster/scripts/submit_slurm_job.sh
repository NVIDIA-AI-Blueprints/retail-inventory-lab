#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: submit_slurm_job.sh --host HOST --remote-path PATH --command COMMAND [options]

Create a temporary Slurm script on a remote cluster host and submit it with sbatch.

Required:
  --host HOST             SSH host for the cluster submit/login node.
  --remote-path PATH      Remote project directory to submit from.
  --command COMMAND       Shell command to run inside the Slurm job.

Options:
  --job-name NAME         Slurm job name. Default: agent-job.
  --slurm-flag FLAG       Raw #SBATCH flag, such as "--time=00:10:00". Repeatable.
  --prelude COMMAND       Shell command inserted before --command. Repeatable.
  --ssh-option OPTION     Extra ssh option. May be repeated.
  --script-name NAME      Remote script filename. Default: .agent-slurm-job.sh.
  --max-queued-jobs N     Refuse submit when squeue --me has N or more jobs. Default: 4. Use 0 to disable.
  --no-submit             Write the remote script but do not run sbatch.
  --help                  Show this help.
EOF
}

host=""
remote_path=""
job_command=""
job_name="agent-job"
script_name=".agent-slurm-job.sh"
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
  for flag in "${slurm_flags[@]}"; do
    printf '#SBATCH %s\n' "$flag"
  done
  printf '\nset -euo pipefail\n'
  printf 'cd %q\n' "$remote_path"
  for prelude in "${preludes[@]}"; do
    printf '%s\n' "$prelude"
  done
  printf '%s\n' "$job_command"
} >"$tmp_script"

remote_script="$remote_path/$script_name"
ssh "${ssh_options[@]}" "$host" "mkdir -p $(printf '%q' "$remote_path") && cat > $(printf '%q' "$remote_script")" <"$tmp_script"

if [[ "$submit" -eq 1 ]]; then
  if [[ "$max_queued_jobs" -gt 0 ]]; then
    queued_jobs="$(
      ssh "${ssh_options[@]}" "$host" \
        "squeue --me --noheader 2>/dev/null | wc -l | tr -d '[:space:]'"
    )"
    if [[ -z "$queued_jobs" || ! "$queued_jobs" =~ ^[0-9]+$ ]]; then
      echo "Could not determine active Slurm job count before submission." >&2
      exit 1
    fi
    if [[ "$queued_jobs" -ge "$max_queued_jobs" ]]; then
      echo "Refusing to submit: squeue --me reports $queued_jobs active jobs, limit is $max_queued_jobs." >&2
      exit 1
    fi
  fi
  ssh "${ssh_options[@]}" "$host" "cd $(printf '%q' "$remote_path") && sbatch $(printf '%q' "$remote_script")"
else
  printf 'Wrote remote Slurm script: %s:%s\n' "$host" "$remote_script"
fi
