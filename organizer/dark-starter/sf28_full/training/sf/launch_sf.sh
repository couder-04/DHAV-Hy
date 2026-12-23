#!/usr/bin/env bash
# launch_sf.sh RUN WARM ARGSFILE : run_sf.sh with a shell-quoted args file (JSON-safe)
D="$(cd "$(dirname "$0")" && pwd)"; RUN=$1; WARM=$2; AF=$3
eval "exec \"$D/run_sf.sh\" \"$RUN\" \"$WARM\" $(cat "$AF")"
