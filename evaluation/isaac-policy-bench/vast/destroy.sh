#!/usr/bin/env bash
# Destroys the instance (irreversible, deletes its disk). You must type the instance id to confirm.
# Usage: INSTANCE_ID=123 vast/destroy.sh
source "$(dirname "$0")/_common.sh"
need_key VAST_API_KEY; : "${INSTANCE_ID:?set INSTANCE_ID}"
echo "This permanently destroys instance $INSTANCE_ID and everything on its disk."
echo "Did you run vast/pull.sh and check ./results ?"
read -r -p "Type the instance id ($INSTANCE_ID) to confirm: " typed
[ "$typed" = "$INSTANCE_ID" ] || { echo "not confirmed, nothing destroyed."; exit 1; }
vast destroy instance "$INSTANCE_ID" -y
echo "destroyed. Billing for this instance has stopped."
