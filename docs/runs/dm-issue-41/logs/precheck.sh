#!/bin/bash
cd /home/lvelho/rd/deep-motion
L=runs/s16-logs/stage16_precheck.log
CMD=".venv/bin/python -X faulthandler -m deep stage16-precheck --r128 runs/r3-straight --r1024 runs/r3-straight-1024 --turn128 runs/r3-turn --turn1024 runs/r3-turn-1024 --fresh128 runs/r4-fresh --fresh1024 runs/r4-fresh-1024 --out docs/runs/dm-issue-41"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
/usr/bin/time -v $CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
exit $rc
