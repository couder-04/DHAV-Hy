#!/usr/bin/env bash
# Searches Vast.ai for single-GPU offers that can run Isaac Sim headless with rendering (needs RT cores: RTX class).
# Usage:  vast/find_offers.sh [GPU_NAME=RTX_4090] [MAX_PRICE_PER_HOUR=1.2] [MIN_DISK_GB=120] [MIN_DOWNLOAD_MBPS=300]
# It only SEARCHES (read-only). The result is saved to vast/.offers.json; rent.sh reads the price from that file.
source "$(dirname "$0")/_common.sh"
need_key VAST_API_KEY
GPU="${1:-RTX_4090}"; MAXP="${2:-1.2}"; DISK="${3:-120}"; INET="${4:-300}"
QUERY="gpu_name=${GPU} num_gpus=1 reliability>0.98 disk_space>=${DISK} inet_down>=${INET} dph<=${MAXP} cuda_vers>=12.4 direct_port_count>=2 rentable=True"
echo "query: $QUERY"
vast search offers "$QUERY" -o 'dph' --raw > "$HERE/.offers.json"
"$PY" "$HERE/offers.py" table "$HERE/.offers.json"
echo
echo "Next: vast/rent.sh <id>   (it will show the hourly price again and ask y/N)"
echo "Reminder: Isaac Sim 5.1.0 needs an RTX-class GPU with RT cores (4090/5090 yes; A100/H100 no). VERIFY the driver and"
echo "RTX 5090 (Blackwell) support on NVIDIA's Isaac Sim 5.1 requirements page before choosing a 5090."
