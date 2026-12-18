import numpy as np
from scipy.stats import wasserstein_distance, entropy, ks_2samp, anderson_ksamp, gaussian_kde, chi2, spearmanr
from scipy.spatial.distance import jensenshannon
from .plot_config import REGIOES_CALORIMETRO, N_BINS_DEFAULT


# =============================================================================
# Métricas Estatísticas
# =============================================================================
def calcular_kl(real_matrix: np.ndarray, fake_matrix: np.ndarray) -> list:
    """
    Calcula a Divergência Kullback-Leibler (KL) anel por anel.
    Retorna uma lista de 100 posições com os valores em bits/nat.
    """
    num_aneis = real_matrix.shape[1]
    kl_divs = []

    for i in range(num_aneis):
        data_real = real_matrix[:, i]
        data_fake = fake_matrix[:, i]
        
        vmin, vmax = min(data_real.min(), data_fake.min()), max(data_real.max(), data_fake.max())
        
        p, _ = np.histogram(data_real, bins=N_BINS_DEFAULT, range=(vmin, vmax), density=True)
        q, _ = np.histogram(data_fake, bins=N_BINS_DEFAULT, range=(vmin, vmax), density=True)
        
        p, q = p + 1e-10, q + 1e-10
        kl_divs.append(entropy(p, q))
        
    return kl_divs

def calcular_wd(real_matrix: np.ndarray, fake_matrix: np.ndarray) -> list:
    """
    Calcula a Distância de Wasserstein anel por anel.
    Retorna uma lista de 100 posições com as distâncias.
    """
    num_aneis = real_matrix.shape[1]
    return [wasserstein_distance(real_matrix[:, i], fake_matrix[:, i]) for i in range(num_aneis)]

def calcular_js(real_matrix: np.ndarray, fake_matrix: np.ndarray, n_bins=None) -> list:
    """
    Calcula a Distância de Jensen-Shannon (JS) anel por anel.
    n_bins None: sqrt(n_real), como em chi2_between_histograms.
    Retorna uma lista com os valores das distâncias.
    """
    num_aneis = real_matrix.shape[1]
    if n_bins is None:
        n_bins = int(np.sqrt(real_matrix.shape[0]))
    js_vals = []

    for i in range(num_aneis):
        data_real = real_matrix[:, i]
        data_fake = fake_matrix[:, i]
        
        vmin, vmax = min(data_real.min(), data_fake.min()), max(data_real.max(), data_fake.max())
        
        p, _ = np.histogram(data_real, bins=n_bins, range=(vmin, vmax), density=True)
        q, _ = np.histogram(data_fake, bins=n_bins, range=(vmin, vmax), density=True)
        

        js_vals.append(jensenshannon(p, q))
        
    return js_vals

def chi2_between_histograms(dados_real, dados_fake, bins=None, n_bins=None, bin_method='quantile_pooled'):
    """
    Calcula chi2 entre dois histogramas com binning estatisticamente correto.
    
    Parâmetros:
        dados_real: array 1D com dados reais
        dados_fake: array 1D com dados gerados
        bins: array com bordas dos bins (opcional, sobrescreve n_bins e bin_method)
        n_bins: número de bins (usado se bins=None; None: sqrt(len(dados_real)))
        bin_method: 'quantile_pooled' (recomendado), 'quantile_real', ou 'equal_width'
    
    Retorna:
        tuple: (chi2_reduced, p_value)
    """
    if bins is None:
        if n_bins is None:
            n_bins = int(np.sqrt(len(dados_real)))
        if bin_method == 'quantile_pooled':
            dados_pooled = np.concatenate([dados_real, dados_fake])
            q = np.linspace(0, 1, n_bins + 1)
            bins = np.quantile(dados_pooled, q)
        
        elif bin_method == 'quantile_real':
            q = np.linspace(0, 1, n_bins + 1)
            bins = np.quantile(dados_real, q)
        
        elif bin_method == 'equal_width':
            dados_min = min(dados_real.min(), dados_fake.min())
            dados_max = max(dados_real.max(), dados_fake.max())
            bins = np.linspace(dados_min, dados_max, n_bins + 1)
        
        else:
            raise ValueError(f"bin_method desconhecido: {bin_method}")
            
    bins = np.unique(bins)
    if len(bins) < 2:
        return 0.0, 1.0
    
    O, _ = np.histogram(dados_real, bins=bins)
    G, _ = np.histogram(dados_fake, bins=bins)
    
    mask = (O + G) > 0
    O_m, G_m = O[mask], G[mask]
    chi2_val = float(np.sum((O_m - G_m)**2 / (O_m + G_m)))
    n_bins_usados = int(mask.sum())
    dof = max(1, n_bins_usados - 1)
    chi2_reduced = chi2_val / dof
    p_value = float(chi2.sf(chi2_val, dof))
    return chi2_reduced, p_value

def calcular_chi2(real_matrix: np.ndarray, fake_matrix: np.ndarray, n_bins=None, bin_method='quantile_pooled') -> tuple:
    """
    Calcula o teste Chi2 anel por anel.
    Retorna (chi2_reduzido, p_valores), dois arrays com uma posição por anel.
    """
    resultados = [
        chi2_between_histograms(real_matrix[:, i], fake_matrix[:, i], n_bins=n_bins, bin_method=bin_method)
        for i in range(real_matrix.shape[1])
    ]
    chi2_reduzido, p_valores = np.array(resultados).T
    return chi2_reduzido, p_valores

def calcular_ks_p(real_matrix: np.ndarray, fake_matrix: np.ndarray) -> np.ndarray:
    """
    Calcula o p-valor do teste KS anel por anel.
    """
    _, p_valores = ks_2samp(real_matrix, fake_matrix)
    return np.asarray(p_valores)

def calcular_ad_p(real_matrix: np.ndarray, fake_matrix: np.ndarray) -> np.ndarray:
    """
    Calcula o p-valor do teste Anderson-Darling k-sample anel por anel.
    O scipy limita o p-valor ao intervalo [0.001, 0.25].
    """
    return np.array([
        anderson_ksamp([real_matrix[:, i], fake_matrix[:, i]]).pvalue
        for i in range(real_matrix.shape[1])
    ])

def calcular_metricas_aderencia(dados_real: np.ndarray, dados_fake: np.ndarray) -> dict:
    """
    Calcula as três métricas de aderência (chi²/dof, KS e Anderson-Darling)
    para dois arrays 1D (uma região do calorímetro).

    Parâmetros
    ----------
    dados_real : np.ndarray (1D)
        Dados reais de uma região.
    dados_fake : np.ndarray (1D)
        Dados sintéticos da mesma região.

    Retorna
    -------
    dict com as chaves:
        'chi2_reduced' : float  — chi²/dof
        'chi2_pvalue'  : float  — p-valor do teste Chi2
        'ks_pvalue'    : float  — p-valor do teste KS
        'ad_pvalue'    : float  — p-valor do teste Anderson-Darling
                                  (limitado a 0.25 pelo scipy quando muito próximo de 1)
    """
    chi2_red, chi2_pval = chi2_between_histograms(dados_real, dados_fake)
    _, ks_pvalue = ks_2samp(dados_real, dados_fake)
    ad_result = anderson_ksamp([dados_real, dados_fake], variant='right')

    return {
        'chi2_reduced': chi2_red,
        'chi2_pvalue':  chi2_pval,
        'ks_pvalue':    ks_pvalue,
        'ad_pvalue':    ad_result.pvalue,
    }


# =============================================================================
# Métricas Físicas do Calorímetro
# =============================================================================
def calcular_energia(matrix: np.ndarray) -> dict:
    """
    Calcula a energia total depositada em cada região do calorímetro.
    Retorna um dicionário mapeando o nome da região para um array NumPy (1D).
    """
    energia_dict = {}
    for nome, inicio, fim in REGIOES_CALORIMETRO:
        energia_regiao = np.sum(matrix[:, inicio:(fim + 1)], axis=1)
        energia_dict[nome] = energia_regiao
        
    return energia_dict

def calcular_r_eta(matrix: np.ndarray) -> dict:
    """
    Razão entre a energia na janela 3x3 (anéis 0-1) e na janela 7x7 (anéis 0-3)
    de cada região do calorímetro.
    Retorna um dicionário mapeando o nome da região para um array NumPy (1D).
    """
    r_eta_dict = {}
    for nome, inicio, fim in REGIOES_CALORIMETRO:
        energia_3x3 = np.sum(matrix[:, inicio:min(inicio + 2, fim + 1)], axis=1)
        energia_7x7 = np.sum(matrix[:, inicio:min(inicio + 4, fim + 1)], axis=1)
        # 1e-10 previne erro matemático de divisão por zero
        r_eta_dict[nome] = energia_3x3 / (energia_7x7 + 1e-10)

    return r_eta_dict

def calcular_e_hfac(matrix: np.ndarray) -> np.ndarray:
    """
    Calcula a fração de energia eletromagnética pela energia total (Em_ET / E_Total).
    Retorna um array NumPy (1D).
    """
    energia_em = np.sum(matrix[:, 0:88], axis=1)
    energia_total = np.sum(matrix[:, :], axis=1)
    return energia_em / (energia_total + 1e-10)

def calcular_e_hfac_alt(matrix: np.ndarray) -> np.ndarray:
    """
    Calcula a razão de energia transversa eletromagnética pela hadrônica (Em_ET / Had_ET).
    Retorna um array NumPy (1D).
    """
    energia_em = np.sum(matrix[:, 0:88], axis=1)
    energia_had = np.sum(matrix[:, 88:100], axis=1)
    return energia_em / (energia_had + 1e-10)


# =============================================================================
# Correlações
# =============================================================================
def calcular_correlacao(matrix: np.ndarray, corr: str = "spearman") -> np.ndarray:
    """
    Matriz de correlação entre as colunas de `matrix` (n_eventos, n_variaveis).
    `corr`: "spearman" (padrão) ou "pearson".
    """
    if corr == "pearson":
        return np.corrcoef(matrix, rowvar=False)
    if corr == "spearman":
        return spearmanr(matrix, axis=0)[0]
    raise ValueError(f"corr deve ser 'spearman' ou 'pearson', recebeu {corr!r}")

def calcular_correlacao_camadas(matrix: np.ndarray, corr: str = "spearman") -> np.ndarray:
    """Matriz de correlação entre as energias das camadas do calorímetro (7x7)."""
    energia = calcular_energia(matrix)
    return calcular_correlacao(np.column_stack([energia[nome] for nome, _, _ in REGIOES_CALORIMETRO]), corr)


# =============================================================================
# Wasserstein entre Pares de Eventos
# =============================================================================
def compute_wasserstein_distribution(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Calcula a distribuição das distâncias de Wasserstein 1D entre todos os
    pares possíveis de amostras de dois conjuntos de dados.
    """
    distances = []
    # Usando len() para iterar no numpy array 2D
    for sample_a in source:
        for sample_b in reference:
            distances.append(wasserstein_distance(sample_a, sample_b))
    return np.array(distances)
