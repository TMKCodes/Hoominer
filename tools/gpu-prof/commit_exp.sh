#!/bin/sh
# Rebuild + verify the embedded kernel, add a row to bench/NOTES.md and commit the experiment.
# usage: commit_exp.sh "<notes row>" "<commit subject>" "<commit body>"
set -e
cd "$(dirname "$0")/../.."
python tools/bench.py --build --embedded --no-save -s 5 > bench/last-run.build.log 2>&1 || { tail -20 bench/last-run.build.log; exit 1; }
grep -q "\[ OK \]" bench/last-run.build.log || { echo "embedded verification did not pass"; tail -20 bench/last-run.build.log; exit 1; }
grep -E "OK|MH/s" bench/last-run.build.log | head -2
python - "$1" <<'PY'
import sys
p='bench/NOTES.md'
s=open(p,encoding='utf-8').read()
s=s.replace("\n\n## Ideas not yet tried", "\n"+sys.argv[1]+"\n\n## Ideas not yet tried",1)
open(p,'w',encoding='utf-8',newline='\n').write(s)
PY
git add algorithms/GPU/OpenCL/Hoohash/Hoohash.cl src/hoohash_cl_data.inc bench/history.jsonl bench/kernels bench/NOTES.md
git commit -q -m "$2" -m "$3" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" 2>/dev/null
git log --oneline -1
