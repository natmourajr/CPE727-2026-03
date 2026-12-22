#!/bin/bash
# Benchmark de custo: jatos JF17 e biblioteca de minbias (gen + simu).
# Uso (dentro da imagem do Lorenzetti): bench_bkg.sh <dir_saida> [nov_jets=20] [nov_mb=4] [nt=16]
set -o pipefail
OUT=$1; NJ=${2:-20}; NMB=${3:-4}; NT=${4:-16}
source /workspaces/lorenzetti/build/lzt_setup.sh > /dev/null
mkdir -p $OUT && cd $OUT
: > times.txt; : > commands.txt
step() { local name=$1; shift
  echo "$*" >> commands.txt
  local t0=$EPOCHREALTIME; "$@" > $name.log 2>&1; local rc=$?; local t1=$EPOCHREALTIME
  printf "%-10s rc=%d  %7.1f s\n" $name $rc $(python3 -c "print($t1-$t0)") | tee -a times.txt
  return $rc; }
step gen_jets  gen_jets.py --nov $NJ --seed 2025 -o jets.EVT.root                         || exit 1
step simu_jets simu_trf.py -i jets.EVT.root -o jets.HIT.root -nt $NT                       || exit 1
step gen_mb1   gen_minbias.py --nov $NMB --seed 77 --pileup-per-bunch-crossing 1 -o mb1.EVT.root || exit 1
step simu_mb1  simu_trf.py -i mb1.EVT.root -o mb1.HIT.root -nt $NT                         || exit 1
ls -la *.root >> times.txt
