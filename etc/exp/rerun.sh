#!/usr/bin/env bash
# rerun every arm at 10 folds (5x2), logging progress
cd ~/gh/enuf-dev
O=etc/exp/out10; L=$O/progress.log
: > $L
for f in full allp allp4 reg reg4 regsk; do
  s=$(date +%s)
  echo "$(date +%H:%M:%S) START $f" >> $L
  python3 -B $f.py > $O/$f.out 2>> $O/$f.err
  echo "$(date +%H:%M:%S) DONE  $f  $(( $(date +%s) - s ))s  $(wc -l < $O/$f.out) rows" >> $L
done
echo "$(date +%H:%M:%S) ALL DONE" >> $L
