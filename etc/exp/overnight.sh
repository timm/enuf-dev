#!/usr/bin/env bash
cd ~/gh/enuf-dev
L=etc/exp/out96/progress.log
# 1. the three missing tabicl runs, in parallel with the local arms
for s in SS-N SS-W SS-X; do
  ( cd ~/gh/tab-dev && FORCE=1 python3 etc/nn.py tabicl \
      ~/gits/moot/optimize/config/$s.csv >/dev/null 2>&1 ) &
done
wait
echo "$(date +%H:%M:%S) tabicl SS-N/W/X done" >> $L
# 2. wait for the local 96-set arms
until grep -q "ALL DONE" $L 2>/dev/null; do sleep 10; done
# 3. rebuild the cache json over regression + config, then the figures
python3 etc/exp/rcache.py > etc/exp/out96/rcache.txt 2>&1
cp ~/tmp/rcache.json etc/exp/out96/ 2>/dev/null
python3 - <<'PY'
for p in ("etc/exp/rtex.py", "etc/exp/rplot.py"):
  s=open(p).read(); s=s.replace("/out68/", "/out96/"); open(p,"w").write(s)
PY
python3 etc/exp/rtex.py  > etc/exp/out96/table.txt 2>&1
python3 etc/exp/rplot.py > etc/exp/out96/plot.txt  2>&1
cd docs && pdflatex -interaction=batchmode regrules.tex >/dev/null 2>&1
echo "$(date +%H:%M:%S) REBUILT  $(head -1 ../etc/exp/out96/table.txt)" >> ../$L
