# Definição das regiões do calorímetro: (Nome, Índice_Inicial, Índice_Final)
REGIOES_CALORIMETRO = [
    ('PS', 0, 7),
    ('EM1', 8, 71),
    ('EM2', 72, 79),
    ('EM3', 80, 87),
    ('HAD1', 88, 91),
    ('HAD2', 92, 95),
    ('HAD3', 96, 99),
]

# Esquema de Cores Padrão
COR_REAL           = 'black'       # Borda dos histogramas sintéticos e linhas de perfil
COR_SINTETICO      = 'dodgerblue'  # Preenchimento dos histogramas reais e barras dos gráficos de métricas
COR_SINTETICO_LINHA = 'steelblue'  # Borda das barras dos gráficos de métricas
COR_SINT_VERDE     = 'greenyellow' # Barras do sintético nos gráficos comparados (treino × val)

# Paleta por target: preenchimento/linha substituem COR_SINTETICO/COR_SINTETICO_LINHA,
# referencia é a cor das linhas tracejadas de referência (α, y = 0, limiares)
PALETAS_TARGET = {
    1: {'preenchimento': COR_SINTETICO, 'linha': COR_SINTETICO_LINHA, 'referencia': 'red'},
    0: {'preenchimento': 'tomato',      'linha': 'darkred',           'referencia': 'black'},
}

def target_color(target: int = 1) -> dict:
    """Paleta de cores do target; cada função de plot escolhe quais cores usar."""
    return PALETAS_TARGET[target]

N_BINS_DEFAULT = 150

# Tamanhos das figuras
FIGSIZE_PADRAO       = (14, 8)   # Figuras de um painel
FIGSIZE_COM_DIFERENCA = (14, 11)  # Barras por anel com o painel da diferença abaixo
FIGSIZE_LADO_A_LADO  = (24, 8)   # Dois painéis lado a lado
FIGSIZE_GRID_REGIOES = (32, 14)  # Grid 2x4: um painel por região do calorímetro
FIGSIZE_GRID_TREINO  = (24, 12)  # Grid 2x3: uma métrica de treino por painel (R3GAN, BVAE)
FIGSIZE_GRID_FOLDS   = (40, 16)  # Grid 2x5: um painel por fold
FIGSIZE_GRID_PARES   = (50, 20)  # Grid 2x10: dois painéis por fold (Wasserstein entre pares)
FIGSIZE_QQ           = (10, 10)  # QQ-plot: quadrado, para a diagonal y = x
FIGSIZE_CORRELACAO   = (24, 7)   # Uma linha de três matrizes de correlação

ALPHA_STEP_KFOLD = 0.3  # alpha dos steps sintéticos de cada fold
