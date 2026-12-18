#!/bin/bash
# Produção do dataset do trabalho final de CPE727 (reprodução do estudo do Micael, escala reduzida).
# Roda DENTRO da imagem lorenzetti/lorenzetti, com o repo em /workspaces/lorenzetti e os dados em /data.
#
#   prod.sh sim  <amostra> <bloco_ini> <bloco_fim> <nov_por_bloco> <nt>
#       amostra: zee | jets | mb1 | mb10   (mb* = bibliotecas de minbias com 1 ou 10 interações/BC)
#       Gera e simula (Geant4) um arquivo HIT por bloco em /data/<amostra>/HIT/.
#
#   prod.sh reco <amostra> <mu> <sigma> <nt> [<bloco_ini> <bloco_fim>]
#       Para cada HIT de /data/<amostra>/HIT/: [merge de pileup] -> digit -> reco -> ntuple.
#       Com a faixa de blocos, processa só os blocos dela (inclusive); sem a faixa, todos.
#       mu=0: sem pileup. Bibliotecas lidas de /data/mb1/HIT e /data/mb10/HIT.
#       Saída em /data/<amostra>/mu<mu>/.
#
# Retomável: blocos cuja saída final já existe são pulados. Cada etapa grava log, e
# times.txt registra rc e duração. Sementes: base da amostra + número do bloco.
set -o pipefail
source /workspaces/lorenzetti/build/lzt_setup.sh > /dev/null 2>&1
MODE=$1; SAMPLE=$2; shift 2
declare -A SEEDBASE=( [zee]=100000 [jets]=200000 [mb1]=300000 [mb10]=400000 )
[ -z "${SEEDBASE[$SAMPLE]}" ] && { echo "amostra inválida: $SAMPLE"; exit 2; }

step() { local log=$1; shift
  echo "$(date -Is) $*" >> commands.txt
  local t0=$EPOCHREALTIME; "$@" > $log 2>&1; local rc=$?; local t1=$EPOCHREALTIME
  printf "%s %-28s rc=%d %8.1f s\n" "$(date -Is)" "$log" $rc $(python3 -c "print($t1-$t0)") | tee -a times.txt
  return $rc; }

gen() { # gen <saida> <nov> <seed>
  case $SAMPLE in
    zee)  gen_zee.py     -o $1 --nov $2 --seed $3 ;;
    jets) gen_jets.py    -o $1 --nov $2 --seed $3 ;;
    mb1)  gen_minbias.py -o $1 --nov $2 --seed $3 --pileup-per-bunch-crossing 1 ;;
    mb10) gen_minbias.py -o $1 --nov $2 --seed $3 --pileup-per-bunch-crossing 10 ;;
  esac; }

if [ "$MODE" = sim ]; then
  B0=$1; B1=$2; NOV=$3; NT=$4
  # Minbias sem partícula de interesse não tem RoI: sem --save-all-hits o HIT sai vazio (0 hits).
  SAVEALL=""; [[ $SAMPLE == mb* ]] && SAVEALL="--save-all-hits"
  mkdir -p /data/$SAMPLE/EVT /data/$SAMPLE/HIT /data/$SAMPLE/logs && cd /data/$SAMPLE/logs
  echo "# sim $SAMPLE blocos $B0-$B1 nov=$NOV nt=$NT commit=$(git -C /workspaces/lorenzetti rev-parse HEAD 2>/dev/null) host=$HOSTNAME" >> commands.txt
  for b in $(seq $B0 $B1); do
    tag=$(printf "%s_%04d" $SAMPLE $b); seed=$(( ${SEEDBASE[$SAMPLE]} + b ))
    [ -s /data/$SAMPLE/HIT/$tag.HIT.root ] && { echo "pula $tag"; continue; }
    step gen_$tag.log  gen /data/$SAMPLE/EVT/$tag.EVT.root $NOV $seed || continue
    step simu_$tag.log simu_trf.py -i /data/$SAMPLE/EVT/$tag.EVT.root -o /data/$SAMPLE/HIT/$tag.tmp.HIT.root -nt $NT $SAVEALL \
      && mv /data/$SAMPLE/HIT/$tag.tmp.HIT.root /data/$SAMPLE/HIT/$tag.HIT.root
  done

elif [ "$MODE" = reco ]; then
  MU=$1; SIG=$2; NT=$3; OUT=/data/$SAMPLE/mu$MU; B0=${4:-0}; B1=${5:-999999}
  # Sem --events-per-job os *_trf.py rodam um job só (1 núcleo). Pedaços de EPJ eventos, juntados com -m.
  EPJ=${LZT_EPJ:-13}; PAR="-nt $NT --events-per-job $EPJ -m"
  mkdir -p $OUT/logs && cd $OUT/logs
  echo "# reco $SAMPLE mu=$MU sigma=$SIG nt=$NT epj=$EPJ blocos=$B0-$B1 commit=$(git -C /workspaces/lorenzetti rev-parse HEAD 2>/dev/null) host=$HOSTNAME" >> commands.txt
  for hit in /data/$SAMPLE/HIT/${SAMPLE}_*.HIT.root; do
    [[ $hit == *.tmp.HIT.root ]] && continue
    tag=$(basename $hit .HIT.root)
    b=$(( 10#${tag##*_} )); (( b < B0 || b > B1 )) && continue
    [ -s $OUT/$tag.NTUPLE.root ] && { echo "pula $tag"; continue; }
    in=$hit
    if [ "$MU" != 0 ]; then
      step merge_$tag.log merge_trf.py -i $hit -o $OUT/$tag.merged.HIT.root \
        --low-pileup-files /data/mb1/HIT --high-pileup-files /data/mb10/HIT \
        --pileup-avg $MU --pileup-sigma $SIG $PAR || continue
      in=$OUT/$tag.merged.HIT.root
    fi
    step digit_$tag.log  digit_trf.py  -i $in -o $OUT/$tag.ESD.root $PAR             || continue
    step reco_$tag.log   reco_trf.py   -i $OUT/$tag.ESD.root -o $OUT/$tag.AOD.root $PAR || continue
    step ntuple_$tag.log ntuple_trf.py -i $OUT/$tag.AOD.root -o $OUT/$tag.tmp.NTUPLE.root $PAR \
      && mv $OUT/$tag.tmp.NTUPLE.root $OUT/$tag.NTUPLE.root
    rm -f $OUT/$tag.merged.HIT.root $OUT/$tag.ESD.root   # mantém AOD (células) e NTUPLE
  done
else
  echo "uso: prod.sh sim|reco ..."; exit 2
fi
