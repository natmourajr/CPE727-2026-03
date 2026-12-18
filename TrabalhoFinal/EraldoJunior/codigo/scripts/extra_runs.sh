#!/bin/bash
# Testes extras do trabalho final. Rodar da raiz do repositório.
#
# Decomposição da queda de desempenho, para anéis sem corte (std) e com corte 2σ (l0):
#   x1_mu0_blocos      µ = 0: treino nos blocos 0-7, teste nos blocos 8-11 (mesma divisão do pileup)
#   x2_mu250_interno   µ = 250: teste em 1/5 dos eventos de µ = 250 (treino e teste no mesmo µ)
#   x3_mu0_para_mu300  treino em µ = 0 (blocos 0-7), teste em µ = 300 (o modelo nunca viu pileup)
#
# Variantes do AutoEncoder (resumo 8 ou 32; encoder congelado ou com ajuste fino):
#   ae_mu0, ae_mu0_l0, ae_mu250_300, ae_mu250_300_l0
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=.venv/bin/python
MAX_JOBS=4

run() {
  local name=$1; shift
  (
    "$PY" scripts/run_experiments.py "$@" --out "results/$name" > "results/$name.log" 2>&1
    echo "$name rc=$? $(date +%T)"
  ) &
  while [ "$(jobs -r | wc -l)" -ge "$MAX_JOBS" ]; do wait -n; done
}

Z0_TR=$(ls data/zee/mu0/zee_000[0-7].NTUPLE.root);   J0_TR=$(ls data/jets/mu0/jets_000[0-7].NTUPLE.root)
Z0_TE=$(ls data/zee/mu0/zee_00{08,09,10,11}.NTUPLE.root); J0_TE=$(ls data/jets/mu0/jets_00{08,09,10,11}.NTUPLE.root)
Z250=$(ls data/zee/mu250/*.NTUPLE.root); J250=$(ls data/jets/mu250/*.NTUPLE.root)
Z300=$(ls data/zee/mu300/*.NTUPLE.root); J300=$(ls data/jets/mu300/*.NTUPLE.root)
Z0=$(ls data/zee/mu0/*.NTUPLE.root);     J0=$(ls data/jets/mu0/*.NTUPLE.root)
AE="--models baseline ae32 ae_ft ae32_ft"

for rings in std l0; do
  s=""; [ "$rings" = l0 ] && s="_l0"
  run "x1_mu0_blocos$s"     --rings "$rings" --sig $Z0_TR --bkg $J0_TR --test-sig $Z0_TE --test-bkg $J0_TE
  run "x2_mu250_interno$s"  --rings "$rings" --sig $Z250 --bkg $J250
  run "x3_mu0_para_mu300$s" --rings "$rings" --sig $Z0_TR --bkg $J0_TR --test-sig $Z300 --test-bkg $J300
  run "ae_mu0$s"       --rings "$rings" --sig $Z0 --bkg $J0 $AE
  run "ae_mu250_300$s" --rings "$rings" --sig $Z250 --bkg $J250 --test-sig $Z300 --test-bkg $J300 $AE
done
wait
echo "fim $(date +%T)"
