#!/usr/bin/env bash
# Stage the S2 raw folders garuda -> param_iuac (test plan 22, task STG). Run through the user's tmux; deletes nothing.
#   stage_data.sh manifest <dir> <manifest.sha256>    SHA-256 of every file under <dir> (sha256sum format, sorted).
#                                                     Hashing ~10 GB is work: on garuda run it inside a PBS job, not on
#                                                     the login node.
#   stage_data.sh route <dest_host>                   on the source machine: can it reach <dest_host> by ssh (key,
#                                                     no prompt)? "direct" or "via laptop".
#   stage_data.sh copy <src> <dest>                   rsync, resumable (--partial, --append-verify), never --delete;
#                                                     src / dest as rsync takes them (host:path or a local path).
#   stage_data.sh verify <dir> <manifest.sha256>      check every file against the manifest (sha256sum -c). In the job,
#                                                     task STG does the same on the compute node.
# Via the laptop: copy garuda:<dir> <laptop dir>, then copy <laptop dir> param_iuac:<dir>, then verify there.
set -euo pipefail
cmd="${1:-}"; shift || true
case "$cmd" in
manifest)
    dir="${1:?dir}"; out="${2:?manifest file}"
    [[ -e "$out" ]] && { echo "refusing: $out exists (nothing is overwritten)"; exit 1; }
    (cd "$dir" && find . -type f ! -name '*.partial' -print0 | sort -z | xargs -0 sha256sum) > "$out.tmp"
    mv "$out.tmp" "$out"
    echo "$(wc -l < "$out") files hashed -> $out"
    ;;
route)
    dest="${1:?dest host}"
    if ssh -4 -o BatchMode=yes -o ConnectTimeout=15 "$dest" true 2>/dev/null; then
        echo "direct: $(hostname) reaches $dest"
    else
        echo "via laptop: $(hostname) cannot reach $dest by key (copy to the laptop first, then on)"
        exit 3
    fi
    ;;
copy)
    src="${1:?src}"; dest="${2:?dest}"
    for a in "$@"; do [[ "$a" == *delete* || "$a" == *remove-source* ]] && { echo "refusing $a"; exit 1; }; done
    # -a keeps times; --partial + --append-verify resume a broken file and check it; no --delete: nothing removed
    rsync -a --partial --append-verify --info=progress2 -e "ssh -4" "$src" "$dest"
    echo "copied $src -> $dest (run: stage_data.sh verify on the destination, or let task STG check it)"
    ;;
verify)
    dir="${1:?dir}"; man="$(readlink -f "${2:?manifest file}")"
    (cd "$dir" && sha256sum --quiet -c "$man") && echo "all $(wc -l < "$man") files match $man"
    ;;
*)
    sed -n '2,16p' "$0"; exit 1
    ;;
esac
