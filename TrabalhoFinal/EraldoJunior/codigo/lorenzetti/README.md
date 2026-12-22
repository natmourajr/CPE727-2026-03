# Lorenzetti: códigos e configurações usados para gerar os dados

Cópia dos arquivos do simulador Lorenzetti que geraram os dados do trabalho, tirados sem alteração do fork
[`esilvaju/lorenzetti`](https://github.com/esilvaju/lorenzetti), commit `e3b889f44739a467de2345f668b2e8f46434767f`
(derivado de [`lorenzetti-ufrj-br/lorenzetti`](https://github.com/lorenzetti-ufrj-br/lorenzetti); o fork só
acrescenta testes em `tests/baseline/`, que não participam da geração). As pastas seguem a estrutura do repositório
original. Licença: GPL-3 (`LICENSE`).

Esta pasta documenta a cadeia de geração; ela não roda sozinha. A execução usa o repositório completo nesse commit
(C++, framework e compilação em `build/` não foram copiados), dentro da imagem
`lorenzetti/lorenzetti@sha256:800d38bf762396054e970117f13c58ed937a6f483d82ae89ce69dfd2e2707466`.

## Cadeia de geração

| Etapa | Script | Configuração |
|---|---|---|
| Geração (Pythia 8) | `generator/filters/scripts/gen_zee.py` | `generator/evtgen/data/zee_config.cmnd`, filtro `generator/filters/python/Zee.py` |
| | `generator/filters/scripts/gen_jets.py` | `generator/evtgen/data/jet_config.cmnd`, filtro `generator/filters/python/JF17.py` |
| | `generator/filters/scripts/gen_minbias.py` | `generator/evtgen/data/minbias_config.cmnd`, filtros `Pileup.py` e `FixedRegion.py` |
| Simulação (Geant4) | `reconstruction/reco/scripts/simu_trf.py` | `geometry/python/` (`DetectorConstruction_v1`), `reconstruction/calorimeter/CaloHitBuilder/python/` |
| Empilhamento (só µ > 0) | `reconstruction/reco/scripts/merge_trf.py` | `reconstruction/calorimeter/CaloCellBuilder/python/PileupMerge.py` |
| Digitalização | `reconstruction/reco/scripts/digit_trf.py` | `reconstruction/calorimeter/CaloCellBuilder/python/`, `geometry/python/` |
| Reconstrução | `reconstruction/reco/scripts/reco_trf.py` | `CaloClusterBuilder/python/`, `CaloRingsBuilder/python/`, `reconstruction/physics/EgammaBuilder/python/` |
| Ntuple | `reconstruction/reco/scripts/ntuple_trf.py` | `reconstruction/io/RootStreamBuilder/python/RootStreamNtupleMaker.py` |

Os pacotes `generator/evtgen/python/` (interface do Pythia 8), `reconstruction/reco/python/` (divisão dos eventos em
jobs paralelos) e `reconstruction/io/RootStreamBuilder/python/` (leitura e escrita dos arquivos EVT, HIT, ESD, AOD e
NTUPLE) são usados por todas as etapas.

**Anéis.** Em `reconstruction/calorimeter/CaloRingsBuilder/python/CaloRingsBuilder.py`, topologia padrão
`N_RINGS = [8, 64, 8, 8, 4, 4, 4]` nas camadas PS, EM1, EM2, EM3, HAD1, HAD2 e HAD3 (100 anéis). O `reco_trf.py`
grava dois conjuntos com essa topologia: `Rings` (sem corte; ramo `cl_rings_Rings` do ntuple) e `RingsL0`
(`DoSigmaCut=True`, corte de 2σ; ramo `cl_ringsL0`).

## Como foi rodado

Os scripts de `../producao/` chamam os desta pasta: `prod.sh sim` faz geração e simulação, e `prod.sh reco` faz
empilhamento, digitalização, reconstrução e ntuple. As filas (`queue_*.sh`) definem as amostras, os blocos, o número
de eventos e as sementes (base da amostra + número do bloco), e `launch.sh` dispara cada fila num container.

Para repetir: clonar o fork no commit acima, compilá-lo em `build/` (instruções do README do Lorenzetti), copiar
`../producao/*.sh` para `production/trabalho-dl/` dentro do checkout e disparar as filas com
`LZT_BASE=<pasta que contém lorenzetti/> bash launch.sh <fila>`. Os ntuples saem em `<LZT_BASE>/data/<amostra>/mu<µ>/`.
