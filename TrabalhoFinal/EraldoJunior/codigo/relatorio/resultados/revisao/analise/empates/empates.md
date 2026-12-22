# SP máximo com e sem tratamento de empates (revisão, achado menor)

`paired_test.weighted_max_sp` percorre os clusters um a um; com notas empatadas, avalia limiares que separariam clusters de mesma nota (o mesmo defeito corrigido em `metrics.max_sp` na seção 17). `stats.weighted_roc` agrupa empates. Diferença com pesos 1, por modelo e fold:

| Rodada | Condição | Notas repetidas (máx. por modelo) | Maior |ΔSP| (pontos) |
|---|---|---|---|
| results | µ = 0, sem corte | 365 | 1.1e-14 |
| results | µ = 0, 2σ | 331 | 1.1e-14 |
| results | µ = 250 → 300, sem corte | 10 | 1.1e-14 |
| results | µ = 250 → 300, 2σ | 31 | 1.1e-14 |
| results/grid | µ = 0, sem corte | 594 | 1.1e-14 |
| results/grid | µ = 0, 2σ | 631 | 1.1e-14 |
| results/grid | µ = 250 → 300, sem corte | 585 | 1.1e-14 |
| results/grid | µ = 250 → 300, 2σ | 477 | 1.1e-14 |
