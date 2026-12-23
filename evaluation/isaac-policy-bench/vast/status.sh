#!/usr/bin/env bash
# Shows the state, ssh endpoint and price of your instance. Usage: INSTANCE_ID=123 vast/status.sh
source "$(dirname "$0")/_common.sh"
need_key VAST_API_KEY; : "${INSTANCE_ID:?set INSTANCE_ID}"
vast show instance "$INSTANCE_ID" --raw | "$PY" -c "
import sys, json
d = json.load(sys.stdin)
d = d[0] if isinstance(d, list) and d else d
keys = ['id','actual_status','cur_state','gpu_name','dph_total','ssh_host','ssh_port','disk_space','duration','start_date']
print({k: d.get(k) for k in keys})
print('GPU rental price per hour:', d.get('dph_total'))
"
echo "ssh endpoint: $(vast ssh-url "$INSTANCE_ID" 2>/dev/null || echo 'not ready yet')"
