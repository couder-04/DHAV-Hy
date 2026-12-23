#!/usr/bin/env bash
# Run several Codex / agy prompts at once, one answer file per job, with no Claude helper in between.
#
# usage: bash fanout.sh JOBS.tsv [MAX_PARALLEL=4] [TIMEOUT_S=1800]
#
# JOBS.tsv, one job per line, tab-separated:
#   tool <TAB> model <TAB> prompt_file <TAB> out_file [<TAB> workdir]
#   tool:  codex | agy
#   model: gpt-6.2-sol, gemini-4-neon-high, gemini-4-hydrogen-high, or "-" for the tool's default
#   workdir: where the tool runs (it reads files from there); default is the current folder
#   blank lines and lines starting with # are skipped
#
# Per job it writes: out_file (the answer), out_file.log (the tool's own messages),
# and prints one line: exit code, attempts, seconds, answer size, out_file.
# Codex runs with a read-only sandbox, so it cannot change files.
set -uo pipefail

jobs_file=${1:?usage: fanout.sh JOBS.tsv [MAX_PARALLEL] [TIMEOUT_S]}
max=${2:-4}
tmo=${3:-1800}

call_tool() {  # tool model prompt out ; runs in the job's workdir
    local tool=$1 model=$2 prompt=$3 out=$4 margs=()
    case $tool in
        codex)
            [[ $model != - ]] && margs=(-m "$model")
            timeout "$tmo" codex exec "${margs[@]}" -s read-only --skip-git-repo-check \
                -o "$out" - < "$prompt" ;;
        agy)
            [[ $model != - ]] && margs=(--model "$model")
            timeout "$tmo" agy -p "$(cat "$prompt")" "${margs[@]}" < /dev/null > "$out" ;;
        *)
            echo "unknown tool: $tool"; return 98 ;;
    esac
}

should_retry() {  # rc out attempt -> return 0 to run the job again
    local rc=$1 out=$2 attempt=$3
    # TODO(human): decide when a job has failed and whether to try it once more.
    return 1
}

run_one() {  # tool model prompt out [workdir]
    local tool=$1 model=$2 prompt out dir=${5:-$PWD} t0=$SECONDS rc attempt=0
    prompt=$(realpath "$3")
    out=$(realpath -m "$4")
    mkdir -p "$(dirname "$out")"
    while :; do
        attempt=$((attempt + 1))
        ( cd "$dir" && call_tool "$tool" "$model" "$prompt" "$out" ) >> "$out.log" 2>&1
        rc=$?
        should_retry "$rc" "$out" "$attempt" || break
        echo "--- retry $((attempt + 1)) after rc=$rc" >> "$out.log"
    done
    printf 'rc=%-3s tries=%s %5ss %8sB  %s\n' "$rc" "$attempt" "$((SECONDS - t0))" \
        "$(wc -c < "$out" 2>/dev/null || echo 0)" "$out"
}

running=0
while IFS=$'\t' read -r tool model prompt out dir; do
    [[ -z ${tool//[[:space:]]/} || $tool == \#* ]] && continue
    run_one "$tool" "$model" "$prompt" "$out" "$dir" < /dev/null &
    if (( ++running >= max )); then wait -n; running=$((running - 1)); fi
done < "$jobs_file"
wait
