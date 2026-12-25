#!/usr/bin/env bash
# the 68-set regression corpus: 57 regression + 11 single-goal config
cd ~/gh/enuf-dev
O=etc/exp/out68; L=$O/progress.log; : > $L
for f in reg reg4; do
  s=$(date +%s); echo "$(date +%H:%M:%S) START $f" >> $L
  python3 -B $f.py > $O/$f.out 2>> $O/$f.err
  echo "$(date +%H:%M:%S) DONE  $f  $(( $(date +%s) - s ))s  $(wc -l < $O/$f.out) rows" >> $L
done
s=$(date +%s); echo "$(date +%H:%M:%S) START regsk" >> $L
~/.venvs/tabicl/bin/python -B regsk.py > $O/regsk.out 2>> $O/regsk.err
echo "$(date +%H:%M:%S) DONE  regsk  $(( $(date +%s) - s ))s  $(wc -l < $O/regsk.out) rows" >> $L
echo "$(date +%H:%M:%S) ALL DONE" >> $L
