# scripts

Scripts de shell para o cluster Slurm: submissão de treinos, análise por fold e Jupyter Lab.

Todos assumem o ambiente conda `wgan` e o repositório em `~/Desktop/WGAN`. Os
jobs de treino gravam stdout e stderr em `outputs/slurm/`.

| Script | Onde rodar | O que faz |
|---|---|---|
| [submit.sh](submit.sh) | cluster | Treino k-fold completo em um job de GPU |
| [submit_cpu.sh](submit_cpu.sh) | cluster | O mesmo, na partição de CPU |
| [submit_kfold_array.sh](submit_kfold_array.sh) | cluster | Um job de cpu por fold (job array) |
| [submit_wass_pairs_array.sh](submit_wass_pairs_array.sh) | cluster | Distâncias de Wasserstein entre pares, um job por fold |
| [submit_busca_fold_array.sh](submit_busca_fold_array.sh) | cluster | Busca de hiperparâmetros: um fold de um trial por job (submetido pela própria busca) |
| [submit_busca_fechar.sh](submit_busca_fechar.sh) | cluster | Busca: junta um trial e lança o próximo (submetido pela própria busca) |
| [submit_busca_cpu.sh](submit_busca_cpu.sh) | cluster | Busca inteira num único job de CPU, folds em processos paralelos |
| [start_jupyter.sh](start_jupyter.sh) | nó de login | Aloca um nó e sobe o Jupyter Lab |
| [connect_jupyter_local.sh](connect_jupyter_local.sh) | seu computador | Abre o Jupyter do cluster no navegador local |
| [docker/](docker/) | qualquer máquina com Docker | Os mesmos scripts, rodando em container ([README](docker/README.md)) |

## Treino

Os scripts recebem região (`et<i>_eta<j>`), target (`0` jets, `1` elétrons) e
nome do treino. O resto da configuração vem de
[training/config.py](../training/config.py). Ver
[training/README.md](../training/README.md#configuração).

```bash
sbatch scripts/submit.sh et2_eta2 1 Kfold_R3GAN_crack_el               # todos os folds, em sequência, 1 job
sbatch scripts/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_crack_el   # 1 job por fold
```

Duas classes ao mesmo tempo, com o mesmo modelo:

```bash
sbatch --job-name=crack_el   scripts/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_crack_el
sbatch --job-name=crack_jets scripts/submit_kfold_array.sh et2_eta2 0 Kfold_R3GAN_crack_jets
```

Opções do job array:

```bash
sbatch --array=3,7 scripts/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_crack_el     # apenas os folds 3 e 7
sbatch --array=0-9%2 scripts/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_crack_el   # no máximo 2 folds ao mesmo tempo
```

- O intervalo padrão é `--array=0-9`. Se `N_FOLDS` mudar, ajuste o intervalo no
  script ou passe `--array` na linha de comando.
- Os logs do array saem em `outputs/slurm/kfold_<job-name>_<jobid>_fold<N>.out` e
  `.err`. O `#SBATCH` não enxerga os argumentos do script, então passe
  `--job-name` para identificar o treino no nome do arquivo. O log também
  começa imprimindo nome, região, target e coluna de likelihood.
- Cada job lê o `training/config.py` quando começa a rodar, não quando é
  submetido. Região, target e nome vêm dos argumentos e não são afetados por
  isso, mas `MODEL` e os hiperparâmetros são: não edite esses valores com folds
  ainda na fila.

## Distâncias de Wasserstein entre pares

```bash
sbatch scripts/submit_wass_pairs_array.sh               # folds 0-9, no máximo 2 ao mesmo tempo
sbatch --array=3,7 scripts/submit_wass_pairs_array.sh   # apenas os folds 3 e 7
```

- Cada job roda `python -m analise.calc_random --fold <N>`, pede 12 GB de
  memória e grava ~4,7 GB em `MNT_DIR/wass_pairs/<experimento>/fold_<N>/`.
- O job falha logo no início se `MNT_DIR` não estiver montado no nó.
- Os logs saem em `outputs/slurm/wass_<jobid>_fold<N>.out` e `.err`.

## Busca de hiperparâmetros

```bash
python -m training.arch_search --iniciar   # no nó de login: lança o trial 0 e a cadeia segue sozinha
sbatch scripts/submit_busca_cpu.sh         # alternativa: tudo num job de CPU Large
```

- Não é preciso chamar `submit_busca_fold_array.sh` nem `submit_busca_fechar.sh`
  à mão; a busca os submete. Para retomar uma cadeia parada:
  `sbatch scripts/submit_busca_fechar.sh <trial>`.
- Os logs saem em `outputs/slurm/busca_<jobid>_fold<N>.out` e
  `outputs/slurm/busca_fechar_<jobid>.out`.
- Detalhes em [training/README.md](../training/README.md#busca-de-hiperparâmetros).

## Jupyter

No nó de login:

```bash
./scripts/start_jupyter.sh [particao] [tempo]   # padrão: cpu 08:00:00
```

O script submete um job com o Jupyter Lab, espera o nó ser alocado, cria um
proxy no nó de login e imprime o link com o token. `Ctrl+C` encerra o Jupyter e
cancela o job.

Do seu computador:

```bash
./scripts/connect_jupyter_local.sh [particao]   # padrão: cpu
```

Conecta por SSH ao nó de login, executa o `start_jupyter.sh` e encaminha a
porta para `localhost`. O usuário e o host do cluster estão fixos no início do
script (`CLUSTER_USER`, `CLUSTER_HOST`).
