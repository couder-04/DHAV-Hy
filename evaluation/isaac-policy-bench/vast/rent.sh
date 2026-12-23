#!/usr/bin/env bash
# Rents ONE instance. Shows the hourly price and a budget estimate and requires an explicit y.
# Usage:  vast/rent.sh OFFER_ID [HOURS_BUDGET=3] [DISK_GB=120]
# Needs VAST_API_KEY and NGC_API_KEY in the environment (NGC key is only used for `docker login nvcr.io` on the instance).
# DESTROY THE INSTANCE WHEN DONE: vast/destroy.sh <instance id>   (billing continues until you do, even when idle).
source "$(dirname "$0")/_common.sh"
need_key VAST_API_KEY; need_key NGC_API_KEY
OFFER="${1:?usage: rent.sh OFFER_ID [HOURS_BUDGET] [DISK_GB]}"; HOURS="${2:-3}"; DISK="${3:-120}"
[ -f "$HERE/.offers.json" ] || { echo "run vast/find_offers.sh first (it saves the offer prices)"; exit 1; }
INFO="$("$PY" "$HERE/offers.py" lookup "$HERE/.offers.json" "$OFFER")" || exit 1
IFS='|' read -r GPU DPH ODISK INET STORAGE <<< "$INFO"
EST="$("$PY" -c "print(f'{float(\"$DPH\")*float(\"$HOURS\"):.2f}')")"
echo "=================================================================="
echo " OFFER $OFFER : $GPU   offered disk ${ODISK} GB   download ${INET} Mb/s"
echo " PRICE : \$${DPH} per hour  (GPU rental; disk storage is billed as well, even when stopped)"
echo " BUDGET: ${HOURS} h x \$${DPH} = about \$${EST} (+ storage). Billing runs until you destroy the instance."
echo " IMAGE : nvcr.io/nvidia/isaac-sim:5.1.0   (large pull; the first start takes a while)"
echo "=================================================================="
confirm "Rent this instance at \$${DPH}/hour?" || { echo "aborted, nothing rented."; exit 1; }
LOGIN="-u \$oauthtoken -p ${NGC_API_KEY} nvcr.io"
ENVS="-e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -e NVIDIA_DRIVER_CAPABILITIES=all -e NVIDIA_VISIBLE_DEVICES=all -e OMNI_KIT_ACCEPT_EULA=YES"
echo "creating instance (login arguments hidden) ..."
OUT="$(vast create instance "$OFFER" --image nvcr.io/nvidia/isaac-sim:5.1.0 --disk "$DISK" --ssh --direct \
      --env "$ENVS" --login "$LOGIN" --label isaac_eval --cancel-unavail \
      --onstart-cmd 'mkdir -p /workspace && touch /workspace/READY' --raw)"
echo "$OUT" | "$PY" -c "import sys,json; d=json.load(sys.stdin); print(d)" 2>/dev/null || echo "$OUT"
ID="$(echo "$OUT" | "$PY" -c "import sys,json; d=json.load(sys.stdin); print(d.get('new_contract',''))" 2>/dev/null || true)"
echo
echo "INSTANCE ID: ${ID:-<see output above>}"
echo "  status : INSTANCE_ID=${ID:-ID} vast/status.sh"
echo "  upload : INSTANCE_ID=${ID:-ID} vast/push.sh"
echo "  DESTROY WHEN DONE: INSTANCE_ID=${ID:-ID} vast/destroy.sh     (or: vastai destroy instance ${ID:-ID})"
