# Representações auto-supervisionadas fora do domínio do ImageNet

Trabalho final de CPE727 (Aprendizado Profundo, PEE/COPPE/UFRJ, 2026/3), de Jomar Júnior de Souza Pereira.
A pergunta: continuar o pré-treino de um MAE nas imagens do próprio domínio compensa a falta de escala?
São sete modelos em dois domínios distantes do ImageNet (EuroSAT e DermaMNIST-C), com k = 5, 20, 100 e 500
rótulos por classe, linear probe, kNN e fine-tuning, e 5 sementes pareadas.

- Relatório: [`report/relatorio.pdf`](report/relatorio.pdf)
- Slides: [`slides/slides.pdf`](slides/slides.pdf)

## Estrutura

```
src/ood_ssl/
├── dataloaders/   EuroSAT e DermaMNIST-C (divisão corrigida por lesão), amostragem k-shot
├── models/        backbones (timm/torchvision), linear probe, kNN, fine-tuning, MAE continuado
└── experiments/   configurações, manifestos, executor retomável, métricas
configs/           manifestos JSONL (uma linha por execução) e best_hp_frozen.json (hiperparâmetros usados)
scripts/           pipelines, preparo dos dados, smoke test, vazão, análise, CKA
tests/             testes (pytest)
slides/, report/   fontes LaTeX; números e tabelas gerados a partir de analysis/ (não editar à mão)
```

Tudo o que é pesado (dados, pesos pré-treinados, features, checkpoints, resultados) fica em `OOD_ROOT`
(padrão: a raiz do repositório).

## Ambiente

### Com uv

```bash
uv sync --extra dev                      # Python >= 3.11; no Linux instala o PyTorch com CUDA 12.8
uv run pytest -m "not slow"              # testes rápidos
uv run python scripts/smoke_test.py      # ponta a ponta com dados sintéticos; roda na CPU
```

### Com Docker

A imagem instala as versões do `uv.lock` (PyTorch 2.11 com CUDA 12.8). O host precisa de GPU NVIDIA com driver
570 ou mais recente e do NVIDIA Container Toolkit. Dados, pesos e resultados ficam num volume montado em `/data`.

```bash
docker build -t ood-ssl .
mkdir -p ood_data
docker run --rm --shm-size=8g -v "$PWD/ood_data:/data" ood-ssl pytest -m "not slow"                 # testes (CPU)
docker run --rm --shm-size=8g -v "$PWD/ood_data:/data" ood-ssl python scripts/smoke_test.py         # smoke test (CPU)
docker run --rm --gpus all --shm-size=8g -v "$PWD/ood_data:/data" ood-ssl python scripts/prepare_data.py
docker run -d --gpus all --shm-size=8g -v "$PWD/ood_data:/data" ood-ssl scripts/pipeline.sh          # experimento completo
```

`--shm-size=8g` dá memória compartilhada aos 8 processos que carregam os dados na GPU (o padrão do Docker, 64 MB, não basta). Sem GPU, os dados são carregados no processo principal, porque os processos auxiliares criados por `fork` travaram na CPU em Docker (Linux arm64); a variável `OOD_NUM_WORKERS` muda esse número. O smoke test na CPU leva alguns minutos e baixa os pesos pré-treinados para `/data` na primeira vez.

A imagem ocupa vários GB, quase tudo bibliotecas CUDA das rodas do PyTorch. Os dados baixados ocupam cerca de 1,2 GB.

## Reproduzir o experimento

1. **Dados**: `python scripts/prepare_data.py` baixa o EuroSAT RGB (Zenodo 7711810) e o DermaMNIST-C
   (Zenodo 12739457) para `OOD_ROOT/data`.
2. **Pipeline principal**: `scripts/pipeline.sh` mede a vazão, roda a busca de hiperparâmetros (k = 100,
   semente 0, validação), congela as escolhas, faz o pré-treino continuado do MAE (`MAE_HOURS`, padrão 2 h por
   conjunto) e roda a fila principal.
3. **Extras**: `scripts/pipeline_extra.sh` (fine-tuning do DINO e do DINOv2) e `scripts/pipeline_extra2.sh`
   (pooling [CLS; média], sementes 5–9 no DermaMNIST-C, SSL4EO-S12 e CKA).

O executor pula toda execução cujo resultado já existe em `OOD_ROOT/results`, então os scripts podem ser
interrompidos e relançados. Para usar os mesmos hiperparâmetros do trabalho em vez de refazer a seleção, copie
`configs/best_hp_frozen.json` para `configs/best_hp.json` (ou para `/data/best_hp.json` no Docker) antes de rodar.

No trabalho, as 1.174 execuções levaram cerca de 13 h numa NVIDIA L40 (48 GB).

## Análise, slides e relatório

Com os resultados em `ood_results/` (cópia de `OOD_ROOT`: `results/`, `logs/`, `analysis/`):

```bash
uv run python scripts/analyze.py                         # analysis/*.csv e figuras
uv run python slides/gen_tikz.py                         # slides/gen/*.tex
uv run python report/gen_tables.py                       # report/gen/*.tex
(cd slides && latexmk -pdf -outdir=build main.tex)
(cd report && latexmk -pdf -outdir=build main.tex)
```

Os passos de LaTeX precisam de uma distribuição TeX local (por exemplo, TeX Live com `latexmk`); eles não estão
na imagem Docker.

## Dados e licenças

- EuroSAT RGB (Helber et al., 2019): MIT; dados Copernicus Sentinel-2 modificados.
- DermaMNIST-C (Abhishek, Jain e Hamarneh, 2024): CC BY 4.0; as imagens derivam do HAM10000 (Tschandl et al., 2018),
  distribuído sob CC BY-NC 4.0. Uso acadêmico.
