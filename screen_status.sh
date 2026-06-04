#!/bin/bash
# Usage: bash screen_status.sh          — show running sessions + latest log lines
#        screen -r preprocess            — attach to preprocessing window
#        screen -r eval_glaucoma         — attach to eval window
#        screen -r train_duke14          — attach to training window (when started)

echo "=== Active screen sessions ==="
screen -list

echo ""
echo "=== preprocess_duke14.log (last 5) ==="
tail -5 /homes/iws/pve2/cse428/logs/preprocess_duke14.log 2>/dev/null || echo "(not started)"

echo ""
echo "=== eval_glaucoma.log (last 5) ==="
tail -5 /homes/iws/pve2/cse428/logs/eval_glaucoma.log 2>/dev/null || echo "(not started)"

echo ""
echo "=== train_duke14.log (last 5) ==="
tail -5 /homes/iws/pve2/cse428/logs/train_duke14.log 2>/dev/null || echo "(not started)"

echo ""
echo "=== GPU usage ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
