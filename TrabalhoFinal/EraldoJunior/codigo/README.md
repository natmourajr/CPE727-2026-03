# Trabalho final — CPE727 Aprendizado Profundo (2026/03)

Classificação elétron × jato no trigger calorimétrico (anéis de energia, simulador Lorenzetti). O trabalho compara o
baseline da tese do Micael (MLP de 5 neurônios) com redes profundas e com classificadores de referência (regressão
logística, cortes, dummy e gradient boosting). Com a geometria da informação da mesma tese, mede quanto cada modelo
muda as shower shapes dos elétrons aceitos.

Referência: M. V. Araújo *et al.*, JINST 21 P08015 (2026), e a tese D.Sc. do Micael (COPPE/UFRJ, 2026), seções
6.4–6.5 e 7.3. O artigo e a apresentação estão na pasta acima (`../artigo.pdf`, `../apresentacao.pdf`).

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/tfdl/` | biblioteca: leitura dos ntuples (`data`), modelos (`models`), treino com validação cruzada (`train`), métricas e pontos de operação (`metrics`), estatística (`stats`), grid search (`grid`), análise exploratória (`eda`), auditoria (`auditoria`), geometria da informação (`gi`) |
| `scripts/` | pontos de entrada: experimentos, grid search, variantes, análises, testes estatísticos e figuras |
| `configs/` | condições e grades do grid search (rodadas 1 e 2), variantes da revisão, análise exploratória e auditoria |
| `tests/` | testes (pytest) com dados sintéticos |
| `producao/` | produção dos dados no Lorenzetti (dentro da imagem Docker do Lorenzetti) |
| `lorenzetti/` | scripts e configurações do Lorenzetti chamados pela produção (geração, simulação, empilhamento, digitalização, reconstrução e ntuple), copiados do commit usado |
| `relatorio/resultados/` | resultados já calculados (tabelas, JSON, CSV), lidos pelas análises e pelas figuras |

## Modelos

| Modelo | Arquitetura | Regularização |
|---|---|---|
| Baseline | 100 anéis → 5 ReLU → 1 (reprodução do v0 do Micael) | — |
| DeepNN | 100 → 128 → 64 → 32 → 1, ReLU | — |
| DeepNN + Regul. | igual, com BatchNorm, dropout 0,3 e weight decay 1e-4 | sim |
| AutoEncoder + Classificador | AE 100 → 64 → 32 → 8 (pré-treino MSE), encoder congelado + 8 → 16 → 1 | — |

Protocolo (tese p. 79–80, 88): teste separado por evento (1/5); k-fold estratificado por evento (k = 5) no restante;
parada no SP máximo da validação; melhor de `--inits` inicializações por fold; limiares calibrados na validação para
P_D = 90/95/99 % (Tight/Medium/Loose). Figuras de mérito: P_D, P_F e SP, média ± desvio entre folds.

## Instalação e testes

Python 3.12, só CPU. Os comandos abaixo rodam de dentro desta pasta.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # instala também o pacote tfdl (pip install -e .)
pytest
```

Com Docker:

```bash
docker build -t tfdl .
docker run --rm tfdl                                     # roda os testes
docker run --rm -v "$PWD/data:/trabalho/data:ro" tfdl python scripts/run_experiments.py ...
```

## Dados

Os ntuples ROOT não acompanham o código (≈ 3 GB). Eles ficam em `data/<amostra>/mu<µ>/*.NTUPLE.root`, nesta pasta:

```
data/zee/mu0   data/zee/mu250   data/zee/mu300
data/jets/mu0  data/jets/mu250  data/jets/mu300
```

Foram gerados com o Lorenzetti (`esilvaju/lorenzetti`, commit `e3b889f`, imagem `lorenzetti/lorenzetti@sha256:800d38bf…`)
pelos scripts de `producao/`: `prod.sh` gera, simula e reconstrói (`prod.sh sim …` e `prod.sh reco …`), `launch.sh`
dispara cada fila (`queue_*.sh`) num container, e as filas registram as amostras, os blocos e as sementes usados. As
amostras são Z→ee e jatos JF17 (E_T > 17 GeV), com bibliotecas de minbias de 1 e 10 interações por BC e merge de
pileup com `merge_trf.py`. A escala é reduzida em relação à tese, então os números absolutos não são comparáveis aos
do Micael. Os scripts e as configurações do Lorenzetti que essa produção chama estão em `lorenzetti/` (ver o README
de lá).

## Como reproduzir

Teste rápido (2 folds, o mínimo do k-fold; 1 inicialização; poucas épocas):

```bash
python scripts/run_experiments.py --sig 'data/zee/mu0/*.NTUPLE.root' --bkg 'data/jets/mu0/*.NTUPLE.root' \
    --out results/teste --folds 2 --inits 1 --max-epochs 3
```

Experimentos completos (uma pasta por condição em `results/`):

```bash
python scripts/run_experiments.py --sig 'data/zee/mu0/*.NTUPLE.root' --bkg 'data/jets/mu0/*.NTUPLE.root' --out results/mu0
#   --rings std|l0: anéis sem corte (cl_rings_Rings, padrão) ou com corte 2σ (cl_ringsL0)
#   --test-sig/--test-bkg: teste independente (treino ⟨µ⟩ ≈ 250, teste ⟨µ⟩ ≈ 300)

# grid search (só na validação) e variantes fixas (ablação, curvas, poucos rótulos, protocolo da tese)
python scripts/grid_search.py --config configs/grid/mu0.toml --out results/grid/mu0
python scripts/variantes.py --cond configs/grid/mu0.toml --variants configs/revisao/ablacao.toml ...
```

Análises sobre resultados prontos:

```bash
python scripts/analyze_same_pd.py results/mu0 results/mu0_l0 results/mu250_300 results/mu250_300_l0
python scripts/paired_test.py              # testes pareados (bootstrap por evento, Nadeau–Bengio)
python scripts/analise_revisao.py ablacao  # também: ic, empates, grid2, rotulos, curvas
python scripts/analise_exploratoria.py tudo
python scripts/auditoria_referencias.py rodar && python scripts/auditoria_referencias.py analisar
python scripts/adabn_test.py --rings std --out results/adabn_std
python scripts/custo_inferencia.py --out results/revisao/analise/custo
```

Figuras:

```bash
python scripts/make_figures.py             # relatorio/figuras/
python scripts/figuras_artigo.py           # relatorio/artigo/figuras/
python scripts/figuras_apresentacao.py     # figuras/apresentacao/
```

Cada script traz no docstring as opções completas. As figuras do artigo e da apresentação usam só o que está em
`relatorio/resultados/`. Quando precisam de um arquivo de `results/` (não incluído), registram o sha256 dele.

MLflow (opcional): `pip install -e ".[mlops]"`; `python scripts/log_mlflow.py` importa as rodadas de `results/`;
depois `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

## Desvios em relação à tese

- Um modelo inclusivo (E_T ≥ 15 GeV, |η| < 2,47) em vez de um por região (E_T, η), por causa do tamanho da amostra.
- Normalização dos anéis por Σ|r| (a tese escreve Σr; com ruído há anéis negativos).
- Rótulo pela origem da amostra (Z→ee = 1, jatos = 0).
- Ordem da D_KL na projeção: D_KL(q ‖ p_t) por padrão (`--kl-order`); a tese não explicita.
