# TSTR

Experimento Train on Synthetic, Test on Real: os dados sintéticos das WGANs podem ser
usados para treinar classificadores?

Para cada região e cada fold das GANs, MLPs são treinadas com dados reais e com os dados
sintéticos de cada modelo (WGAN-GP, R3GAN e β-VAE, este nas duas amostragens), seguindo o procedimento do
[neuralnet-lightning](https://github.com/ringer-ufrj-br/neuralnet-lightning) e mudando só os
dados. Todas as fontes são comparadas nos mesmos eventos reais, que nem as GANs nem as MLPs
viram, com as métricas do tabelão deles: $P_D$, $SP$ e $F_A$ por ponto de operação.

| Arquivo | Papel |
|---|---|
| [config.py](config.py) | Tudo que muda de experimento para experimento |
| [dados.py](dados.py) | Valida as pastas das WGANs e monta os conjuntos de um fold |
| [treino.py](treino.py) | Treina todas as MLPs de um fold das GANs |
| [avaliacao.py](avaliacao.py) | Calcula as métricas de uma região (tabela longa) |
| [report.py](report.py) | Junta as regiões e monta o tabelão |
| [metrics.py](metrics.py) | SP e pontos de operação, copiados do neuralnet-lightning |
| [models/](models/) | Classificadores (`MLP` e `CNN`); `MODELOS` liga o nome da config à classe |

## Divisão dos dados: validação cruzada aninhada

```
Região R, classe c (target 1 e target 0)

Reais ──┬── val_idx_k ─────────────────────────────────────────> teste
        └── treino_k ──┬───────────────────────────────────────> fonte real
                       └──> WGAN do fold k ──> mesmo nº de sintéticos ──> fonte sintética

Cada fonte (fold externo k):
    StratifiedKFold(N_FOLDS_INTERNOS) × N_INITS     (procedimento do neuralnet-lightning)
      fold interno i: treino ──> MLP;  validação ──> early stopping (val_sp)
      melhor init de cada fold interno ──> notas em validação e teste
```

- **Fold externo** (`fold_teste`): o fold das GANs. O teste é o `val_idx` daquele fold,
  que as GANs do fold não viram. As duas classes precisam ter o mesmo `N_FOLDS`.
- **Fold interno** (`fold_validacao`): o k-fold estratificado dentro de cada fonte. Como ele
  só reparte eventos que a GAN já viu, não há vazamento para o teste.
- A MLP sintética não usa dados reais nem no treino nem na seleção.
- O `pos_weight` é calculado no treino de cada fold interno (ruído / sinal).
- `z` tem semente própria por fold e classe: elétrons e jatos não saem do mesmo ruído.
- Os sintéticos entram como saem da desnormalização, sem
  passar novamente por `nomr_energy`. Os reais estão em norm1. Entrada com os 100 anéis.

Por região, são `N_FOLDS` × `N_FOLDS_INTERNOS` × `N_INITS` × 5 fontes (1.250 com 10 × 5 × 5).

## Classificadores

- **MLP:** 100 anéis → densa 5 (ReLU) → 1.
- **CNN 1D:** 100 anéis → conv 16 (5, *same*, ReLU) → max pooling 2 → conv 32 (5, *same*, ReLU)
  → densa 16 (ReLU) → 1. São 28.321 parâmetros, menos que os ~30,4 mil eventos de treino de cada
  fold interno no crack.

Nos dois, a sigmoide da saída é aplicada na perda (BCE com logits) e na avaliação. O resto do
procedimento (folds, inicializações, early stopping, LR, lote) é o mesmo.

## Avaliação

Como no `evaluate` do neuralnet-lightning, para a melhor inicialização de cada fold interno:

- **validação:** o conjunto inteiro da fonte (inclusive os eventos de treino), como a
  "região inteira" deles. As notas guardam `validacao_ids`, os eventos fora do treino
  daquele fold interno.
- **teste:** o `val_idx` do fold externo.
- **teste_sem_copia:** o teste sem os eventos com cópia idêntica no treino real. ~73% dos jatos
  de teste do crack têm cópia no treino (PLANO.md, seção 2). Sobram ~200 jatos por fold.
  **Não é uma amostra representativa:** ficam quase só jatos que aparecem uma vez, que são mais
  parecidos com elétrons. No fold 0 (classificador real, ponto tight), F_A ≈ 11% neles e 1–2% nos
  repetidos; contando cada cluster uma vez, ~6%. Não é memorização do classificador: a F_A dos jatos
  únicos é parecida dentro e fora do treino interno.

Em cada conjunto, as notas passam por sigmoid e o corte de cada ponto de operação é o
quantil $(1 - P_D)$ das notas do sinal **daquele mesmo conjunto**. Por isso o $P_D$ sai igual
ao alvo, e a comparação se lê em $SP$ e $F_A$.

O tabelão mostra média ± desvio das linhas de cada (fonte, conjunto, região, ponto de
operação): `N_FOLDS` × `N_FOLDS_INTERNOS` linhas (50). As linhas de um mesmo fold externo
compartilham a GAN e o teste; o desvio mistura a variação do treino das MLPs com a
variação entre GANs. A tabela integrada soma as contagens das regiões em cada
(fold_teste, fold_validacao) antes da média, como a do neuralnet-lightning.

## Configuração

Edite [config.py](config.py) antes de cada experimento.

| Variável | Papel |
|---|---|
| `NOME_EXPERIMENTO` | Pasta em `outputs/TSTR/` |
| `FONTES_SINTETICAS` | Fonte → amostragem (`gan`, `completa` ou `media`) |
| `REGIOES` | Região (`et<i>_eta<j>`, bins do neuralnet-lightning) → fonte → pastas k-fold de cada classe |
| `MODELO` | Classificador padrão, chave de `models.MODELOS`; `--modelo` na linha de comando substitui |
| `N_FOLDS_INTERNOS`, `N_INITS` | K-fold interno e inicializações por fold interno |
| `SEED` | Partição interna; os pesos usam `SEED`, fold externo, fold interno e init |
| `MAX_EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `PATIENCE` | Treino da MLP |
| `PONTOS_OPERACAO` | $P_D$ alvo de cada ponto de operação |

Os dados reais vêm do `DATA_PATH` de [../config.py](../config.py), que precisa ser o mesmo
do treino das WGANs. O `val_idx.npy` guarda posições nas linhas lidas, então outra pasta de
dados pode apontar para eventos errados sem gerar erro.

## Rodando

A partir da raiz do repositório:

```bash
# Treino: um job de CPU por fold das GANs (125 MLPs cada)
sbatch scripts/submit_tstr_array.sh et2_eta2
# ou localmente, um fold
python -m TSTR.treino --regiao et2_eta2 --fold 3

# CNN, em GPU
sbatch --partition=gpu --exclude=caloba65 scripts/submit_tstr_array.sh et2_eta2 CNN

# Avaliação de uma região (--modelo CNN para a CNN), depois de todos os folds treinados
python -m TSTR.avaliacao --regiao et2_eta2

# Tabelão com todas as regiões avaliadas
python -m TSTR.report
```

## Saída

```
outputs/TSTR/<NOME_EXPERIMENTO>/<MODELO>/
├── config.json
├── <regiao>/
│   ├── fold_XX/<fonte>/
│   │   ├── checkpoints/interno_<i>_init_<m>.ckpt / .json
│   │   ├── historico/interno_<i>_init_<m>/metrics.csv
│   │   └── notas_interno_<i>.npz      # logits e rótulos de validação e teste
│   └── metricas/folds_long.csv        # uma linha por fonte × conjunto × fold_teste × fold_validacao × ponto
└── tabelao/
    ├── agregado.csv, integrado_long.csv
    ├── pareado.csv                    # fonte sintética − real, por fold externo, com Wilcoxon
    ├── <conjunto>_<ponto>.tex / .html
    └── <conjunto>_integrado.tex / .html
```

## Diferenças em relação ao neuralnet-lightning

A discutir com o orientador:

- **Entrada da MLP:** todos os 100 anéis, em vez de metade.
- **Validação cruzada aninhada:** o procedimento deles roda dentro de cada fold das GANs,
  e o teste é o `val_idx` desse fold, não a região inteira.
- **Agregação:** média ± desvio sobre `N_FOLDS` × `N_FOLDS_INTERNOS` linhas, e não só sobre
  os folds.

## Em aberto

- Corte calculado no próprio teste ou em dados já vistos pela MLP.
- Normalizar os sintéticos com `nomr_energy`, em um experimento posterior.
- Usar metade dos anéis, depois do resultado inicial.

## Aumentação (real + sintético)

Com `--aumentacao`, as fontes são as de `FONTES_AUMENTADAS`: os reais do treino do fold externo mais a
mesma quantidade de sintéticos. O fold interno reparte só os reais; os sintéticos entram inteiros no
treino de cada fold interno (ali, 1,25 sintético por real), e o early stopping e a escolha da
inicialização usam só reais. Grava em `outputs/TSTR/<NOME_EXPERIMENTO>_aumentacao/`.

```bash
sbatch --partition=gpu --exclude=caloba65 scripts/submit_tstr_array.sh et2_eta2 CNN --aumentacao
sbatch --dependency=afterok:<job> scripts/submit_tstr_avaliacao.sh et2_eta2 CNN --aumentacao
```

A figura do artigo (Figura 6) sai de `artigo/imagens_artigo.py` (item 7), que lê a tabela longa
copiada em `artigo/dados/tstr_aumentacao/<MODELO>/folds_long.csv`.
