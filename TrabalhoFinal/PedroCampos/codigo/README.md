# Geração de anéis do Ringer na região do crack com WGAN-GP, R3GAN e β-VAE

**Autor:** Pedro Henrique Batista Campos
**Disciplina:** CPE727 — Aprendizado Profundo (COPPE/UFRJ)

Código do trabalho final. O [artigo](../artigo.pdf) e a [apresentação](../apresentacao.pdf) estão na pasta acima.

O trabalho compara três modelos generativos, WGAN-GP, R3GAN e β-VAE, na geração dos 100 anéis do Ringer
(trigger de elétrons do ATLAS) na região do crack: 1,37 ≤ |η| < 1,54 e 30 ≤ E_T < 40 GeV. Cada modelo é
treinado separadamente para elétrons e para jatos, em validação cruzada de 10 folds. A avaliação principal é o
TSTR (Train on Synthetic, Test on Real): um classificador elétron × jato treinado só com eventos gerados e testado
em eventos reais, comparado ao mesmo classificador treinado com eventos reais. Testes estatísticos anel a anel
completam a avaliação.

## Estrutura

| Pasta ou arquivo | Conteúdo |
|---|---|
| [config.py](config.py) | Caminhos dos dados (`DATA_PATH`), das saídas (`outputs/`) e do armazenamento compartilhado (`MNT_DIR`) |
| [data_handler.py](data_handler.py) | Leitura dos anéis em parquet (polars), seleção da região e da classe, corte de qualidade e normalização |
| [utils.py](utils.py) | Grade de E_T e η, leitura dos dados reais e geração de sintéticos a partir de um checkpoint |
| [models/](models/) | Modelos generativos (PyTorch Lightning) e variantes do gerador e do crítico |
| [training/](training/) | Treino k-fold e busca de hiperparâmetros com Optuna ([README](training/README.md)) |
| [analise/](analise/) | Métricas estatísticas e gráficos real × sintético ([README](analise/README.md)) |
| [TSTR/](TSTR/) | Classificadores MLP e CNN treinados com cada fonte de dados e tabelas de P_D, SP e F_A ([README](TSTR/README.md)) |
| [scripts/](scripts/) | Submissão de jobs no Slurm e no Docker, Jupyter no cluster ([README](scripts/README.md)) |
| [scripts/experimentos/](scripts/experimentos/) | Jobs de cada experimento, inclusive os treinos finais do artigo |
| [notebooks/](notebooks/) | Relatórios dos treinos k-fold, do TSTR e da análise do conjunto de dados |
| [Colunas_Dados.md](Colunas_Dados.md) | Esquema das tabelas do conjunto de dados |
| [Dockerfile](Dockerfile), [requirements.txt](requirements.txt) | Ambiente de execução |

## Ambiente

O código foi executado com Python 3.11, PyTorch 2.7.1 e CUDA 11.8, num ambiente conda chamado `wgan`, em um
cluster Slurm com GPU.

```bash
conda create -n wgan python=3.11
conda activate wgan
pip install -r requirements.txt
```

A imagem do [Dockerfile](Dockerfile) tem as mesmas versões e roda o treino sem Slurm e sem conda
(ver [scripts/docker/README.md](scripts/docker/README.md)):

```bash
docker build -t wgan .
```

Todos os comandos abaixo rodam a partir desta pasta (`codigo/`), como módulos (`python -m ...`).

## Dados

Os dados são a simulação MC21 do ATLAS usada no Ringer, sem a restrição de 2σ de ruído no cálculo dos anéis
(esquema em [Colunas_Dados.md](Colunas_Dados.md)). Esse conjunto **não é público** e não está neste repositório.
Os eventos são arquivos parquet com a coluna `trig_L2_calo_rings` (100 anéis por evento).

Os caminhos em [config.py](config.py) são absolutos e apontam para o cluster do laboratório. Antes de rodar,
troque `DATA_PATH` pela pasta dos dados e `MNT_DIR` por uma pasta com espaço para as saídas grandes.

Seleção usada no artigo (`--regiao et2_eta2`):

- **Elétrons** (`--target 1`): eventos que passam no critério `lhtight`.
- **Jatos** (`--target 0`): eventos que falham no critério `lhvloose`.

## Modelos

A chave do modelo é passada com `--model` e é uma entrada de `MODELOS` em [models/\_\_init\_\_.py](models/__init__.py).
O nome indica a formulação de treino e os componentes do gerador:

| Componente no artigo | Sufixo da chave | Arquivo |
|---|---|---|
| Arquitetura comum (resize conv no gerador, crítico convolucional, EMA nas GANs) | `_Base` | [models/base.py](models/base.py) |
| Coordenadas dos anéis (CoordConv) | `_Coord` | [models/coordconv.py](models/coordconv.py) |
| Fixação dos anéis constantes | `_Mask` | [models/mascara.py](models/mascara.py) |
| Normalização multiplicativa da soma | `_SoftMult` | [models/soft_mult.py](models/soft_mult.py) |

As formulações estão em [models/WGAN.py](models/WGAN.py) (WGAN-GP), [models/R3GAN.py](models/R3GAN.py) e
[models/BVAE.py](models/BVAE.py) (β-VAE com σ do decodificador aprendido). As demais entradas de `MODELOS` são
variantes testadas durante o desenvolvimento e não entram nos resultados do artigo.

Os três modelos do artigo usam os três componentes:

| Modelo | Chave |
|---|---|
| WGAN-GP | `WGAN_GP_Coord_SoftMult_Mask` |
| R3GAN | `R3GAN_Coord_SoftMult_Mask` |
| β-VAE | `BVAE_Coord_SoftMult_Mask` |

## Reproduzindo os resultados do artigo

### 1. Treino dos modelos generativos

São seis treinos k-fold (três modelos × duas classes), com 10 folds e 600 épocas cada. Os valores-padrão vêm de
[training/config.py](training/config.py); os valores que mudam entre os modelos são passados com `--set`.
Os comandos abaixo treinam um fold; `--fold` vai de 0 a 9 (sem `--fold`, os 10 folds rodam em sequência).

```bash
EP="--set MAX_EPOCHS=600 --set CHECKPOINT_EPOCAS=[300] --set ESCALA_INIT_SAIDA=0.1"
GAN="--set SCHEDULER_G_KWARGS.eta_min=5e-5 --set SCHEDULER_C_KWARGS.eta_min=2e-4"
R3="--set HIPERPARAMETROS.gamma_final=0.02 --set HIPERPARAMETROS.epocas_gamma=300"
VAE="--set HIPERPARAMETROS.sigma_decoder=\"compartilhado\" --set OPTIMIZER_G_KWARGS.lr=2e-4 --set SCHEDULER_G_KWARGS.eta_min=2e-4"

# Elétrons
python -m training.train_kfold --regiao et2_eta2 --target 1 --fold 0 --model WGAN_GP_Coord_SoftMult_Mask --nome Kfold_WGAN_GP_final $EP $GAN
python -m training.train_kfold --regiao et2_eta2 --target 1 --fold 0 --model R3GAN_Coord_SoftMult_Mask   --nome Kfold_R3GAN_final   $EP $GAN $R3
python -m training.train_kfold --regiao et2_eta2 --target 1 --fold 0 --model BVAE_Coord_SoftMult_Mask    --nome Kfold_BVAE_V5_final $EP $VAE

# Jatos
python -m training.train_kfold --regiao et2_eta2 --target 0 --fold 0 --model WGAN_GP_Coord_SoftMult_Mask --nome Kfold_WGAN_GP_jatos_final $EP $GAN
python -m training.train_kfold --regiao et2_eta2 --target 0 --fold 0 --model R3GAN_Coord_SoftMult_Mask   --nome Kfold_R3GAN_jatos_final   $EP $GAN $R3
python -m training.train_kfold --regiao et2_eta2 --target 0 --fold 0 --model BVAE_Coord_SoftMult_Mask    --nome Kfold_BVAE_jatos_final    $EP $VAE
```

No cluster, os mesmos treinos foram submetidos como job array, um job por fold:
[submit_etapa2_final.sh](scripts/experimentos/submit_etapa2_final.sh) (WGAN-GP e R3GAN de elétrons) e
[submit_final_v5_jatos.sh](scripts/experimentos/submit_final_v5_jatos.sh) (β-VAE de elétrons e os três modelos
de jatos).

Cada fold grava em `outputs/checkpoints/<nome>/fold_XX/checkpoints/` o `last.ckpt`, o `config.json` com a
configuração usada, o `metrics.csv` com as perdas por época e as estatísticas de normalização do treino daquele
fold. A divisão dos folds depende só da semente (`SEED = 42`), então os três modelos recebem as mesmas partições.

### 2. TSTR

As pastas dos seis treinos já estão em `REGIOES` de [TSTR/config.py](TSTR/config.py). Para cada fold das redes
geradoras, o treino ajusta os classificadores com dados reais e com os sintéticos de cada modelo:

```bash
python -m TSTR.treino --regiao et2_eta2 --fold 0                # MLP, um fold externo (0 a 9)
python -m TSTR.treino --regiao et2_eta2 --fold 0 --modelo CNN   # CNN
python -m TSTR.avaliacao --regiao et2_eta2                      # métricas, depois dos 10 folds
python -m TSTR.report                                           # tabelas de P_D, SP e F_A
```

No Slurm: `sbatch scripts/submit_tstr_array.sh et2_eta2 [CNN]` e, depois,
`sbatch scripts/submit_tstr_avaliacao.sh et2_eta2 [CNN]`. As tabelas ficam em
`outputs/TSTR/<NOME_EXPERIMENTO>/<MODELO>/tabelao/`. O procedimento completo está no
[README do TSTR](TSTR/README.md).

### 3. Avaliação estatística

As métricas por anel (distância de Jensen-Shannon, testes χ², KS e Anderson-Darling, R_η, correlação) estão em
[analise/stats.py](analise/stats.py), e as versões por fold, em [analise/kfold/](analise/kfold/). A diversidade
usa a distância de Wasserstein entre pares de eventos:

```bash
python -m analise.calc_wass_pairs --fold 0
```

O nome do treino analisado fica no início de `main()` em [calc_wass_pairs.py](analise/calc_wass_pairs.py).

### 4. Notebooks

| Notebook | Conteúdo |
|---|---|
| [analise/Analise_Dataset.ipynb](notebooks/analise/Analise_Dataset.ipynb) | Caracterização dos anéis reais da região |
| [analise/Resultado_TSTR.ipynb](notebooks/analise/Resultado_TSTR.ipynb) | Tabelas e comparação pareada do TSTR |
| [analise/Relatorio_wasserstein_pairs.ipynb](notebooks/analise/Relatorio_wasserstein_pairs.ipynb) | Distâncias de Wasserstein entre pares de eventos |
| [kfold/Relatorio_kfold_\*_crack.ipynb](notebooks/kfold/) | Relatório de um treino k-fold de cada modelo: curvas de treino e métricas por anel, média ± desvio entre folds |
| [kfold/Relatorio_kfold_padronizado.ipynb](notebooks/kfold/Relatorio_kfold_padronizado.ipynb) | Modelo do relatório k-fold, para qualquer treino |

Os notebooks estão com as saídas da última execução. Os relatórios k-fold leem a pasta de checkpoints indicada no
início de cada um; para outro treino, troque o nome da pasta.

## Observações

- Os scripts de [scripts/](scripts/) supõem o ambiente conda `wgan` e o repositório em `~/Desktop/WGAN` no
  cluster. Ajuste o `cd` no início de cada script para outro caminho.
- Alguns comentários citam `PLANO.md`, `etapa2.md` e outras notas de planejamento. São notas internas do
  desenvolvimento e não fazem parte desta entrega.
