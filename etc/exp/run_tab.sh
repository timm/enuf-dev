#!/usr/bin/env bash
# TabICL on CPU: on MPS it OOMs past ~80k training cells (20 GiB limit).
# The old cache rig ran CPU too.  CELLS skips the few very wide sets.
cd ~/gh/enuf-dev
O=etc/exp/out4k; P=~/.venvs/tabicl/bin/python
export NN_DEVICE=cpu CELLS=250000
log(){ echo "$(date +%H:%M:%S) $*" >> $O/progress.log; }
log "START tabicl reg (cpu, cells<=250k)"
RESUME=$O/tabicl_reg.out $P etc/exp/nn2.py tabicl reg >> $O/tabicl_reg.out 2>>$O/tabicl_reg.err
log "DONE  tabicl reg $(grep -c . $O/tabicl_reg.out)"
log "START tabicl cls"
RESUME=$O/tabicl_cls.out $P etc/exp/nn2.py tabicl cls >> $O/tabicl_cls.out 2>>$O/tabicl_cls.err
log "DONE  tabicl cls $(grep -c . $O/tabicl_cls.out)"
log "ALL DONE"
