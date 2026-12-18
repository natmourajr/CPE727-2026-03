# Código — Comparação de Arquiteturas Profundas para a Identificação Online de Elétrons com os Anéis do Calorímetro do ATLAS na Run 4

Gabriel Henrique Braga Lisboa

## Descrição

Código do experimento descrito no artigo (`../artigo.pdf`). São comparados cinco classificadores (MLP só com anéis, MLP com anéis e variáveis de chuveiro, KAN, CNN1D e FT-Transformer) na separação entre elétrons e jatos hadrônicos com os 100 anéis da etapa rápida de calorimetria (FastCalo) do trigger do ATLAS, em simulação da Run 4 com ⟨μ⟩ = 200. A comparação é feita para $30 \le E_T < 40$ GeV em duas regiões: barril ($|\eta| < 0{,}8$) e crack ($1{,}37 \le |\eta| < 1{,}54$).

Protocolo:

- validação cruzada estratificada com 5 folds e seed 512, com os mesmos folds para todos os modelos;
- entropia cruzada binária ponderada, Adam com taxa de aprendizado $10^{-3}$, lotes de 1024 eventos;
- parada antecipada pelo índice SP máximo de validação, com paciência de 25 épocas e limite de 300;
- várias inicializações por fold, das quais é mantida a de maior SP de validação (ver `config.yaml`);
- figuras de mérito nos pontos de operação Tight, Medium, Loose e Very Loose ($P_D$ de 99,58%, 99,76%, 99,80% e 99,84%), sobre os eventos de validação de cada fold, reportadas como média ± desvio padrão entre os folds.

## Organização dos arquivos

| Arquivo / pasta | Conteúdo |
|---|---|
| `fastcalo_loader/` | leitura dos arquivos parquet, seleção de sinal e ruído de fundo por região e pré-processamento (normalização dos anéis e padronização das variáveis de chuveiro) |
| `fastcalo_models/` | MLP, CNN1D, KAN e FT-Transformer |
| `binary_training/` | módulo Lightning, validação cruzada, índice SP e avaliação nos pontos de operação |
| `config.yaml` | caminhos, colunas do dataset, hiperparâmetros de treino e pontos de operação |
| `common.py` | funções compartilhadas pelos scripts |
| `train.py` | treino de um modelo em uma região (todos os folds e inicializações, ou um par específico) |
| `evaluate.py` | escolha da melhor inicialização por fold e cálculo das figuras de mérito |
| `measure_cost.py` | tempo de inferência em CPU de todos os modelos |
| `analysis.py` | tabelas, figuras e testes estatísticos pareados do artigo |
| `run_all.sh` | executa todas as etapas acima |
| `Dockerfile`, `requirements.txt` | ambiente de execução |

Os testes unitários estão em `*/test_*.py`.

## Dados

Os dados são simulações Monte Carlo internas da colaboração ATLAS (sinal Z→ee e ruído de fundo de dijatos JZ0–JZ9, ⟨μ⟩ entre 190 e 210) e não podem ser distribuídos publicamente. São cerca de 13 GB em 74 arquivos parquet, que devem ser colocados em `dados/mu200/` (todos os arquivos `*.parquet` dentro dessa pasta são lidos). O caminho pode ser alterado em `config.yaml` ou com `--data-path` em cada script.

Colunas utilizadas:

- `trig_L2_calo_rings`: os 100 anéis do FastCalo, em uma coluna de listas;
- `trig_L2_calo_et` (MeV) e `trig_L2_calo_eta`;
- `trig_L2_calo_{reta,eratio,rhad1,fracs1,weta2,wstot}`: variáveis de chuveiro;
- `target` (1 para sinal), `id` e `bkg_provenance` (fatia JZ do ruído de fundo);
- `mc_isTruthElectronFromZ`, `mc_isTruthElectronAny`, `el_lhmedium` e `el_lhvloose`: seleção de treino.

O sinal são elétrons verdadeiros vindos de Z que passam no critério LHMedium; o ruído de fundo são jatos das fatias JZ0–JZ3 sem associação a elétron verdadeiro e que falham no LHVLoose.

## Construção da imagem

A partir desta pasta:

```bash
docker build -t cpe727-gabriellisboa .
```

## Execução

Tudo de uma vez (treinos já feitos são pulados):

```bash
docker run --rm -v "$PWD/dados:/app/dados" -v "$PWD/resultados:/app/resultados" cpe727-gabriellisboa
```

Por etapas, dentro do container (ou em um ambiente com `pip install -r requirements.txt`):

```bash
docker run --rm -it -v "$PWD/dados:/app/dados" -v "$PWD/resultados:/app/resultados" cpe727-gabriellisboa bash

python train.py --model ftt --region crack                  # todos os folds e inicializações
python train.py --model ftt --region crack --fold 2 --init 1
python evaluate.py --model ftt --region crack
python measure_cost.py                                      # custo de inferência de todos os modelos
python analysis.py                                          # tabelas e figuras do artigo
./run_all.sh mlp kan                                        # treino e avaliação só destes modelos
```

Os modelos são `mlp_rings`, `mlp`, `kan`, `cnn1d` e `ftt`, e as regiões, `barrel` e `crack`.

Testes unitários:

```bash
docker run --rm cpe727-gabriellisboa python -m pytest
```

## Requisitos de hardware

O código roda apenas em CPU e não precisa de GPU. Os resultados do artigo foram obtidos em uma máquina com 18 threads e 16 GB de RAM, onde o experimento completo leva algumas horas, a maior parte delas no treino da KAN, da CNN1D e do FT-Transformer. Os tempos de inferência medidos por `measure_cost.py` dependem do processador.

## Resultados esperados

Para cada modelo e região, em `resultados/<modelo>/<regiao>/`:

| Arquivo | Conteúdo |
|---|---|
| `checkpoints/fold_F_init_I.{ckpt,json}` | pesos da época de maior SP de validação e resumo do treino |
| `history/fold_F_init_I.csv` | loss de treino, loss de validação e SP de validação por época |
| `folds/val_indices_fold_F.npy` | eventos de validação de cada fold |
| `scores/fold_F.parquet` | saída da melhor inicialização do fold para todos os eventos da região |
| `folds_long.csv` | PD, FA e SP por fold e ponto de operação, AUC e custo |
| `best_model.json` | melhor fold e inicialização pelo SP de validação |

`analysis.py` escreve as tabelas do artigo em `resultados/tabelas/` e as figuras em `resultados/figuras/`.

Probabilidade de falso alarme no ponto Tight (%, média ± desvio padrão entre os folds) e tempo de inferência em lote obtidos:

| Modelo | Barril | Crack | Inferência [µs/evento] |
|---|---|---|---|
| MLP (anéis) | 0,28 ± 0,02 | 2,99 ± 0,52 | 0,04 |
| MLP | 0,22 ± 0,02 | 1,49 ± 0,36 | 0,04 |
| KAN | 0,18 ± 0,03 | 2,02 ± 1,16 | 11 |
| CNN1D | 0,24 ± 0,03 | 1,36 ± 0,42 | 28 |
| FT-Transformer | 0,19 ± 0,01 | 1,17 ± 0,35 | 11 |
