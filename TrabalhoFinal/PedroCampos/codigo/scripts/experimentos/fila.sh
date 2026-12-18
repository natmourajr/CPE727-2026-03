#!/bin/bash
# Submete um script de array em blocos de no máximo 5 tarefas; cada bloco espera o anterior terminar
# (--dependency=afterany), então nunca há mais de 5 GPUs ocupadas por esta fila.
# Uso: bash scripts/experimentos/fila.sh <script> <n_tarefas> [job_anterior] [-- args do script]
# Imprime os ids dos jobs; o último pode ser passado como job_anterior da próxima fila.
SCRIPT="${1:?script}"; N="${2:?n_tarefas}"; DEP="${3:-}"
shift $(( $# >= 3 ? 3 : $# )); [ "${1:-}" = "--" ] && shift
BLOCO=5
for ((ini = 0; ini < N; ini += BLOCO)); do
  fim=$(( ini + BLOCO - 1 < N - 1 ? ini + BLOCO - 1 : N - 1 ))
  DEP_ARG=(); [ -n "$DEP" ] && DEP_ARG=(--dependency=afterany:$DEP)
  DEP=$(sbatch --parsable "${DEP_ARG[@]}" --array=$ini-$fim%$BLOCO "$SCRIPT" "$@")
  echo "$DEP $ini-$fim"
done
