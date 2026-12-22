# training

Configuração e scripts de treino. Todos são executados como módulo, a partir da
raiz do repositório (`python -m training.<script>`).

| Arquivo | Papel |
|---|---|
| [config.py](config.py) | Tudo que muda de treino para treino |
| [config_search.py](config_search.py) | Configuração só da busca de hiperparâmetros (estudo, modelo, região, target, espaço de busca) |
| [run_config.py](run_config.py) | Monta o modelo a partir da configuração e grava `config.json` e `metrics.csv` |
| [train_kfold.py](train_kfold.py) | Treino k-fold: todos os folds ou um único |
| [train.py](train.py) | Treino de um único fold (`TARGET_FOLD`) |
| [arch_search.py](arch_search.py) | Busca de hiperparâmetros com Optuna, cada trial treinado em todos os folds |

## Configuração

Nome do treino, região e target vêm da linha de comando e são obrigatórios em
`train_kfold.py` e `train.py`:

| Argumento | Valor | Vira no `config.json` |
|---|---|---|
| `--nome` | Nome do treino (pasta em `outputs/checkpoints/`) | `TRAIN_NAME` |
| `--regiao` | Rótulo `et<i>_eta<j>` da grade do neuralnet-lightning | `REGIAO`, `MIN_ET`, `MAX_ET`, `MIN_ETA`, `MAX_ETA` |
| `--target` | `1` elétrons, `0` jets | `TARGET`, `CONTAINER_LH_COL` |

A grade está em `utils.ET_EDGES` e `utils.ETA_EDGES`:

- E_T (GeV): `et0` 15–20, `et1` 20–30, `et2` 30–40, `et3` 40–50 e `et4` ≥ 50.
- |η|: `eta0` 0–0,8 (barril), `eta1` 0,8–1,37 (barril estendido),
  `eta2` 1,37–1,54 (crack), `eta3` 1,54–2,37 e `eta4` 2,37–2,5 (tampa).

Os intervalos são fechados à esquerda.

A seleção depende do target (`utils.coluna_lh`). Com target 1, ficam os
elétrons que passam no `lhtight`. Com target 0, ficam os jets que **falham** no
`lhvloose`.

Como esses valores não ficam em arquivo, treinos de regiões e classes diferentes
podem rodar ao mesmo tempo no cluster. O restante vem de [config.py](config.py):

| Grupo | Variáveis |
|---|---|
| Folds | `SEED`, `N_FOLDS`, `TARGET_FOLD` |
| Treino | `MAX_EPOCHS`, `BATCH_SIZE`, `VAL_BATCH_SIZE` |
| Arquitetura | `MODEL`, `Z_DIM`, `NUM_CHANNELS_G`, `NUM_CHANNELS_C` |
| Hiperparâmetros do modelo | `HIPERPARAMETROS[MODEL]` (WGAN-GP: `n_critic`, `lambda_gp`; R3GAN e R3GAN_Soft: `gamma_inicial`, `gamma_final`) |
| Otimizadores | `OPTIMIZER_{G,C}_CLASS`, `OPTIMIZER_{G,C}_KWARGS` |
| Schedulers | `SCHEDULER_{G,C}_CLASS`, `SCHEDULER_{G,C}_KWARGS` |

Otimizadores e schedulers são classes do PyTorch (`torch.optim`,
`torch.optim.lr_scheduler`). Para treinar sem scheduler, use `None` na classe e
`{}` nos kwargs.

Todos os nomes em MAIÚSCULAS são gravados em `config.json` ao lado do
checkpoint; as classes são salvas pelo nome.

Caminhos de saída e caminho dos dados ficam no `config.py` da raiz, não aqui.

## Treino k-fold

```bash
python -m training.train_kfold --regiao et2_eta2 --target 1 --nome Kfold_R3GAN_crack_el            # todos os folds
python -m training.train_kfold --regiao et2_eta2 --target 1 --nome Kfold_R3GAN_crack_el --fold 3   # apenas o fold 3
```

Para cada fold:

1. Os eventos são embaralhados uma vez com a semente `SEED` e divididos em
   `N_FOLDS` partes. Uma parte é a validação e as demais formam o treino.
2. A média e o desvio por anel são calculados apenas no treino do fold e
   aplicados também à validação, sem vazamento.
3. O modelo é treinado com a semente `SEED + fold_idx`.
4. A validação serve só para a métrica `val_js_mean` (divergência de
   Jensen-Shannon média entre reais e sintéticos); ela não interrompe o treino
   nem seleciona checkpoint.

Como a divisão depende só de `SEED` e cada fold tem a própria semente, o
resultado de um fold é o mesmo rodando todos em sequência ou cada um em seu
próprio job. Para um job por fold no Slurm, use
[scripts/submit_kfold_array.sh](../scripts/submit_kfold_array.sh).

## Treino de um único fold

```bash
python -m training.train --regiao et2_eta2 --target 1 --nome Kfold_R3GAN_crack_el
```

Treina apenas o fold `TARGET_FOLD`, com a semente `SEED`.

## O que é gravado

Em `outputs/checkpoints/<TRAIN_NAME>/fold_XX/checkpoints/`:

| Arquivo | Conteúdo |
|---|---|
| `last.ckpt` | Pesos ao final da última época (não há checkpoints intermediários) |
| `config.json` | Configuração usada |
| `metrics.csv` | `critic_loss`, `generator_loss`, `lr_g`, `lr_c` e `val_js_mean` por época |
| `mean_rings.npy`, `std_rings.npy` | Estatísticas de normalização do treino do fold |

No `metrics.csv`, as métricas de treino e de validação de uma mesma época ficam
em linhas separadas. Para uma linha por época:
`pd.read_csv(caminho).groupby("epoch").mean()`.

## Cuidados

- **`MODEL` e os hiperparâmetros ainda vêm de `config.py`.** Dá para rodar o
  mesmo modelo em regiões e classes diferentes ao mesmo tempo. Já modelos
  diferentes ao mesmo tempo continuam sujeitos ao cuidado abaixo, sobre jobs na
  fila.
- **Mesmo `--nome`, mesma pasta.** Treinar de novo com o mesmo nome
  sobrescreve checkpoint, configuração e métricas. `train.py` e
  `train_kfold.py` gravam no mesmo caminho: com o mesmo `TRAIN_NAME`,
  `train.py` sobrescreve o fold `TARGET_FOLD` do k-fold.
- **Jobs na fila leem o `config.py` quando começam a rodar.** Editar o arquivo
  com folds ainda pendentes faz esses folds treinarem com os valores novos. O
  `config.json` de cada fold registra o que foi usado.
- **`train.py` e `train_kfold.py --fold N` usam sementes diferentes** (`SEED` e
  `SEED + N`), então o mesmo fold dá pesos diferentes em cada um.

## Busca de hiperparâmetros

```bash
python -m training.arch_search --iniciar   # SLURM: lança o trial 0; a cadeia segue sozinha
python -m training.arch_search --local     # CPU Large: tudo neste processo (scripts/submit_busca_cpu.sh)
```

Cada trial treina os `N_FOLDS` folds de `kfold_gan`, com a mesma divisão, os
mesmos stats de normalização por fold e a mesma semente (`SEED + fold`) do
treino k-fold. Ao fim de cada fold, o modelo gera tantos sintéticos quanto o
`val_idx` (semente 42, como em `utils.gerar_dados_sinteticos`). A distância de
Jensen-Shannon por anel entre eles e os reais do `val_idx`, na escala de
energia normalizada, é calculada com `analise.stats.calcular_js`, a mesma
função dos notebooks. O valor do trial, que o Optuna minimiza, é a média sobre
os folds da JS média entre os 100 anéis.

### Configuração ([config_search.py](config_search.py))

| Grupo | Variáveis |
|---|---|
| Estudo | `STUDY_NAME`, `N_TRIALS`, `MAX_TENTATIVAS`, `SAIDA_DIR` (em `MNT_DIR`) |
| Execução | `N_PARALELO` (SLURM, `%N` do array), `N_PROCESSOS` e `THREADS_POR_PROCESSO` (`--local`) |
| Dados e modelo | `MODEL`, `REGIAO` (rótulo `et<i>_eta<j>`), `TARGET` |
| Espaço de busca | `ESPACO_BUSCA` |

A configuração de um trial é a de [config.py](config.py), com modelo, região e
target de `config_search.py` e os valores sorteados por cima. Épocas, batch,
semente, schedulers etc. continuam vindo de `config.py`.

As chaves de `ESPACO_BUSCA` têm os mesmos nomes de `config.py`. Cada folha é uma
lista de valores (`suggest_categorical`) ou `{"low", "high"}`, opcionalmente
com `"log"` ou `"step"` (`suggest_int` se os limites forem inteiros, senão
`suggest_float`). Dicionários sem `low`/`high` são níveis de aninhamento:

```python
ESPACO_BUSCA = {
    "NUM_CHANNELS_G": [8, 16, 32],
    "OPTIMIZER_G_KWARGS": {"lr": {"low": 5e-5, "high": 1e-3, "log": True}},
    "HIPERPARAMETROS": {"gamma_inicial": {"low": 0.01, "high": 0.5, "log": True}},  # kwargs de MODEL
}
```

Toda chave precisa existir em `config.py` (em `HIPERPARAMETROS`, na entrada de
`MODEL`). Caso contrário, `--iniciar` falha antes de submeter qualquer job. O
modelo é montado pelo mesmo `run_config.build_model` dos treinos, e a
configuração pelo mesmo `run_config.montar_config` (com `TRAIN_NAME` =
`STUDY_NAME`).

### Encadeamento no SLURM

1. `--iniciar` cria o estudo (ou o retoma), sorteia o trial (`ask`), grava
   `params.json` e submete o array dos folds
   (`scripts/submit_busca_fold_array.sh`, `--array=0-9%N_PARALELO`) e um job
   `scripts/submit_busca_fechar.sh` com `--dependency=afterany` do array.
2. Cada job de fold lê `params.json`, treina e grava `resultado.json`.
3. O job fechar verifica quais folds têm `resultado.json`:
   - Se falta algum, reenvia só os que faltam, até `MAX_TENTATIVAS` submissões
     do trial. Depois disso, o trial é marcado como `FAIL`.
   - Se estão todos, faz o `tell` com a média, grava os atributos do trial e
     lança o próximo, até `N_TRIALS` trials concluídos (`COMPLETE` ou `FAIL`).

Só `--iniciar`, `--fechar` e `--local` acessam o banco do Optuna; os folds
leem apenas `params.json`. Se a cadeia parar (por exemplo, o job fechar falhou),
retome com `sbatch scripts/submit_busca_fechar.sh <trial>`. Relançar
`--local` retoma um trial interrompido a partir dos folds que faltam.

### O que é gravado

Em `MNT_DIR/arch_search/<STUDY_NAME>/`:

| Arquivo | Conteúdo |
|---|---|
| `optuna_study.db` | Estudo do Optuna |
| `trial_XXXX/params.json` | Hiperparâmetros sorteados (`"CHAVE.sub": valor`) |
| `trial_XXXX/tentativas.json` | Quantas vezes o trial foi submetido |
| `trial_XXXX/resultado_trial.json` | JS média, desvio entre folds, JS de cada fold e média por camada |
| `trial_XXXX/fold_YY/` | `last.ckpt`, `config.json`, `metrics.csv`, `mean_rings.npy`, `std_rings.npy`, `val_idx.npy`, `js_por_anel.npy` e `resultado.json` |

Cada trial também guarda no Optuna (`user_attrs`) `js_desvio_folds`, `js_folds` e
`js_<camada>` para cada camada de `REGIOES_CALORIMETRO` (PS, EM1–3, HAD1–3), que
aparecem em `study.trials_dataframe()`.

### Cuidados

- **O `val_idx` escolhe os hiperparâmetros.** É o mesmo conjunto usado como
  teste no TSTR e nos notebooks de análise, então as avaliações posteriores
  nele ficam otimistas. Isso foi aceito e precisa constar no texto do TCC.
- **Os jobs leem `config.py` e `config_search.py` quando começam a rodar.**
  Editar esses arquivos com a cadeia em andamento muda os trials seguintes; o
  `config.json` de cada fold registra o que foi usado.
- **SQLite em disco de rede.** Seguro aqui porque um só processo escreve por
  vez. Não rode `--local` e a cadeia do SLURM no mesmo estudo ao mesmo tempo.
