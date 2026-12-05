#!/bin/bash
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-41/sigma-model/logs/sigma_model_r3_tail.log
CMD=".venv/bin/python docs/runs/dm-issue-41/sigma_model_tail.py --out docs/runs/dm-issue-41/sigma-model/sigma_model_r3_tail.txt"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files; script uncommitted until this record's commit)" > $L
$CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
exit $rc
