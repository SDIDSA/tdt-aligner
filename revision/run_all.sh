# Every GPU run of the revision, one after another. Safe to restart: finished ones are skipped.
cd "$(dirname "$0")"
for job in "v3 ls" "v3 ifa" "hybrid110 ls" "v2 ls" "tdt1b ls"; do
  set -- $job
  if [ -f "outputs/$1_$2.meta.json" ]; then echo "$1 $2 done already"; continue; fi
  echo "== $1 $2 $(date +%H:%M)"
  python -u run.py --model $1 --set $2 2>&1 | grep --line-buffered -E '^[0-9]+/|records|Error|Traceback'
done
[ -f outputs/baselines_dropped.jsonl ] || python dropped.py cuda 2>&1 | grep -E 'utterances|Error|Traceback'
echo "all finished $(date +%H:%M)"
