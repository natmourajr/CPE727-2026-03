#!/bin/bash
# Mede o custo de merge -> digit -> reco -> ntuple com pileup, em 40 eventos de Z->ee (bloco 0),
# para estimar o custo da produção. 250 e 300 = valores do Micael (treino e teste, tese p. 88). Bibliotecas: /data/mb1/HIT e /data/mb10/HIT.
# Resultado em /data/bench_pu/times.txt.
source /workspaces/lorenzetti/build/lzt_setup.sh > /dev/null 2>&1
B=/data/bench_pu; mkdir -p $B && cd $B
step() { local log=$1; shift
  local t0=$EPOCHREALTIME; "$@" > $log 2>&1; local rc=$?; local t1=$EPOCHREALTIME
  printf "%s %-24s rc=%d %8.1f s\n" "$(date -Is)" "$log" $rc $(python3 -c "print($t1-$t0)") | tee -a times.txt
  return $rc; }
PAR="-nt 40 --events-per-job 1 -m"
for MU in 0 100 250 300; do
  in=$B/zee_0000.HIT.root
  if [ $MU != 0 ]; then
    step merge_mu$MU.log merge_trf.py -i $in -o $B/mu$MU.merged.HIT.root --nov 40 \
      --low-pileup-files /data/mb1/HIT --high-pileup-files /data/mb10/HIT \
      --pileup-avg $MU --pileup-sigma 0 $PAR || continue
    in=$B/mu$MU.merged.HIT.root
  fi
  step digit_mu$MU.log  digit_trf.py  -i $in -o $B/mu$MU.ESD.root --nov 40 $PAR || continue
  step reco_mu$MU.log   reco_trf.py   -i $B/mu$MU.ESD.root -o $B/mu$MU.AOD.root $PAR || continue
  step ntuple_mu$MU.log ntuple_trf.py -i $B/mu$MU.AOD.root -o $B/mu$MU.NTUPLE.root $PAR
done
