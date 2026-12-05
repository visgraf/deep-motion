#!/bin/bash
# #41 P-D18 item 2: R3's straight path again at 1024 spp, the original scene, seeds 47000 + k (no render has used them)
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-41/noise-part/logs/render_straight_1024b.log
CMD=".venv/bin/python -m deep stage5b2-render --path straight_long --start 0.897,-1.541,90 --height 1.6 --blend scenes/classroom/classroom_eye.blend --step 0.01 --width 720 --spp 1024 --device OPTIX --drop-exr --run runs/r3-straight-1024b --seed-base 47000"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
/usr/bin/time -v $CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
exit $rc
