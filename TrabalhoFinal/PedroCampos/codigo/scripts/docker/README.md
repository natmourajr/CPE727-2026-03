# scripts/docker

Versões dos scripts de [scripts/](..) que rodam o treino e a análise em container
Docker (imagem do [Dockerfile](../../Dockerfile)), sem SLURM e sem conda. Rodam
na máquina onde forem chamados. Ela precisa ter Docker e, para usar GPU, o
NVIDIA Container Toolkit.

Antes de cada execução, os scripts reconstroem a imagem `wgan` (`docker build`,
com o pip em cache). Assim, o container usa o código atual, inclusive o
`training/config.py`.

| Script | Equivale a | O que faz |
|---|---|---|
| [submit.sh](submit.sh) | `submit.sh` | Treino k-fold completo num container com GPU |
| [submit_cpu.sh](submit_cpu.sh) | `submit_cpu.sh` | O mesmo, sem GPU |
| [submit_kfold_array.sh](submit_kfold_array.sh) | `submit_kfold_array.sh` | Um container por fold |
| [submit_wass_pairs_array.sh](submit_wass_pairs_array.sh) | `submit_wass_pairs_array.sh` | Wasserstein entre pares, um container por fold |
| [submit_busca_cpu.sh](submit_busca_cpu.sh) | `submit_busca_cpu.sh` | Busca inteira num container de CPU (`--local`) |
| [submit_busca_fold_array.sh](submit_busca_fold_array.sh) | `submit_busca_fold_array.sh` | Refaz folds de um trial da busca |
| [submit_tstr_array.sh](submit_tstr_array.sh) | `submit_tstr_array.sh` | TSTR, um container por fold externo |
| [submit_tstr_avaliacao.sh](submit_tstr_avaliacao.sh) | `submit_tstr_avaliacao.sh` | Tabelas do TSTR |
| [start_jupyter.sh](start_jupyter.sh) | `start_jupyter.sh` | Jupyter Lab num container, com o repositório montado |
| [connect_jupyter_local.sh](connect_jupyter_local.sh) | `connect_jupyter_local.sh` | Jupyter numa máquina remota com Docker, via SSH |

Os argumentos são os mesmos dos scripts originais:

```bash
./scripts/docker/submit.sh et2_eta2 1 Kfold_R3GAN_crack_el
FOLDS=3,7 PARALELO=2 ./scripts/docker/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_crack_el
./scripts/docker/start_jupyter.sh gpu
```

## Diferenças em relação ao SLURM

- O `--array` vira `FOLDS` (ex.: `0-9`, `3,7`; padrão `0-9`). O `%N` vira
  `PARALELO`: padrão 1, ou 5 no TSTR.
- Os logs saem em `outputs/docker/`, em vez de `outputs/slurm/`.
- Os limites do `#SBATCH` (`--cpus-per-task`, `--mem`) viram `--cpus` e
  `--memory` do `docker run`.
- Não há equivalente de `submit_busca_fechar.sh`. O `--fechar` e o `--iniciar`
  lançam jobs com `sbatch`, que não existe no container. A busca encadeada
  continua no cluster. No Docker, use `submit_busca_cpu.sh`.
- Os scripts de [experimentos/](../experimentos) não foram portados. Eles
  chamam `sbatch scripts/...`.

## Volumes e variáveis

Os caminhos de dados em [config.py](../../config.py) são absolutos. Dentro do
container, eles ficam sempre nesses mesmos caminhos. No host, eles podem ser
outros:

| Variável | Padrão | O que é |
|---|---|---|
| `WGAN_DATA_PATH` | `DATA_PATH` de config.py | Pasta dos dados no host (montada só leitura) |
| `WGAN_MNT_DIR` | `MNT_DIR` de config.py | Pasta `MNT_DIR` no host |
| `WGAN_GPUS` | `all` | Valor de `--gpus`; vazio roda sem GPU |
| `WGAN_IMAGEM` | `wgan` | Nome da imagem |
| `WGAN_NO_BUILD` | `0` | `1` pula o `docker build` |

O script só monta uma pasta de host se ela existir. `outputs/` sempre é
montada. Os containers rodam com o seu usuário, para não deixar arquivos de
root no repositório.
