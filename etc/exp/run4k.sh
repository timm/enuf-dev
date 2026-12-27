#!/usr/bin/env bash
cd ~/gh/enuf-dev
O=etc/exp/out4k; P=~/.venvs/tabicl/bin/python
log(){ echo "$(date +%H:%M:%S) $*" >> $O/progress.log; }
( log "START lgbm reg";  $P etc/exp/nn2.py lgbm reg > $O/lgbm_reg.out  2>$O/lgbm_reg.err
  log "DONE  lgbm reg  $(grep -c . $O/lgbm_reg.out)"
  log "START lgbm cls";  $P etc/exp/nn2.py lgbm cls > $O/lgbm_cls.out  2>$O/lgbm_cls.err
  log "DONE  lgbm cls  $(grep -c . $O/lgbm_cls.out)"; touch $O/.lgbm_done ) &
( log "START tabicl reg"; $P etc/exp/nn2.py tabicl reg > $O/tabicl_reg.out 2>$O/tabicl_reg.err
  log "DONE  tabicl reg $(grep -c . $O/tabicl_reg.out)"
  log "START tabicl cls"; $P etc/exp/nn2.py tabicl cls > $O/tabicl_cls.out 2>$O/tabicl_cls.err
  log "DONE  tabicl cls $(grep -c . $O/tabicl_cls.out)"; touch $O/.tabicl_done ) &
wait
log "ALL DONE"
