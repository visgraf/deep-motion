#!/bin/bash
# #39: the fresh path at 1024 spp, then at 128 spp (sequential, one GPU)
cd /home/lvelho/rd/deep-motion
rc_all=0
for spec in "1024 39000 runs/r4-fresh-1024" "128 39500 runs/r4-fresh"; do
  set -- $spec
  LOG=runs/s15b-logs/render-fresh-$1.log
  CMD=".venv/bin/python -m deep stage5b2-render --path turn90_right --start=-2.1,-0.6,90 --height 1.6 --blend scenes/classroom/classroom_eye.blend --step 0.01 --width 720 --spp $1 --device OPTIX --drop-exr --seed-base $2 --run $3"
  echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD))" > $LOG
  /usr/bin/time -v $CMD >> $LOG 2>&1
  rc=$?
  echo "$(date -Is) exit $rc" >> $LOG
  [ $rc -ne 0 ] && rc_all=$rc && break
done
exit $rc_all
