#!/bin/bash
# #41 run 2 (P-D19): T0 and T1 on R3 (development) and the fresh path (judged), sigma^'s model M2+Q from sigma_model_r3.json
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-41/logs/stage16_all.log
CMD=".venv/bin/python -X faulthandler -m deep stage16 --tiers all --sigma-from docs/runs/dm-issue-41/sigma-model/sigma_model_r3.json --sigma-candidate M2+Q --r128 runs/r3-straight --r1024 runs/r3-straight-1024 --turn128 runs/r3-turn --turn1024 runs/r3-turn-1024 --fresh128 runs/r4-fresh --fresh1024 runs/r4-fresh-1024 --n-cache runs/stage11-cache --turn-n-cache runs/stage14-turn-cache --workers 12 --out docs/runs/dm-issue-41"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
/usr/bin/time -v $CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
md5sum -c --quiet runs/s16-logs/n-caches-before.md5 > docs/runs/dm-issue-41/logs/n_caches_md5_after_run2.log 2>&1
echo "$(date -Is) N caches md5 check exit $? (168 files, against runs/s16-logs/n-caches-before.md5)" >> docs/runs/dm-issue-41/logs/n_caches_md5_after_run2.log
exit $rc
