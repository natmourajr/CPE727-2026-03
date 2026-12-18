"""
Busca de hiperparâmetros com Optuna, treinando cada trial em todos os folds.

Cada trial treina os N_FOLDS folds da divisão de training/split.kfold_gan, com os
hiperparâmetros sorteados de config_search.ESPACO_BUSCA. Cada fold compara a sua
validação (val_idx) com a mesma quantidade de sintéticos pela distância de
Jensen-Shannon por anel (analise.stats.calcular_js, a mesma dos notebooks). O valor
do trial é a média, sobre os folds, da JS média entre os anéis.

Uso:
    # SLURM, encadeado: cria o estudo e lança o primeiro trial
    python -m training.arch_search --iniciar

    # Chamados pelos scripts do SLURM (scripts/submit_busca_*.sh)
    python -m training.arch_search --fold 3 --trial 0   # treina um fold de um trial
    python -m training.arch_search --fechar --trial 0   # junta o trial e lança o próximo

    # CPU Large: todos os trials num único job, N_PROCESSOS folds em paralelo
    python -m training.arch_search --local

Encadeamento no SLURM (um trial por vez):
    --iniciar → ask → array de folds + job "fechar" (afterany do array)
    fechar → folds sem resultado? reenviar só esses (até MAX_TENTATIVAS)
           → todos prontos: tell(média) → ask → próximo array + fechar

Só --iniciar, --fechar e --local acessam o banco do Optuna. Os jobs dos folds leem
os hiperparâmetros de params.json, na pasta do trial.

Atenção: a busca escolhe os hiperparâmetros olhando o val_idx de cada fold, o mesmo
conjunto usado como teste no TSTR e nos notebooks de análise. Avaliações posteriores
nesse conjunto ficam otimistas.
"""

import argparse
import copy
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import optuna
import torch
import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import TensorDataset, DataLoader

import config as cfg
from training import config_search as scfg
from training.run_config import montar_config, ler_rings, build_model, MetricsLogger
from training.split import kfold_gan
from data_handler import nomr_energy, Norm_Rings, Denorm_Rings
from analise.stats import calcular_js
from analise.plot_config import REGIOES_CALORIMETRO
from utils import gerar_tensores_falsos

SEMENTE_GERACAO = 42  # a mesma de utils.gerar_dados_sinteticos (notebooks de análise)
SCRIPT_FOLDS = os.path.join(cfg.PROJECT_ROOT, "scripts", "submit_busca_fold_array.sh")
SCRIPT_FECHAR = os.path.join(cfg.PROJECT_ROOT, "scripts", "submit_busca_fechar.sh")


# ---------------------------------------------------------------------------
# Configuração de um trial
# ---------------------------------------------------------------------------
def config_base() -> dict:
    """training/config.py com modelo, região e target de config_search (montar_config).

    Mesmo formato de config.json: HIPERPARAMETROS é só a entrada de MODEL.
    """
    return montar_config(scfg.REGIAO, scfg.TARGET, nome=scfg.STUDY_NAME, model=scfg.MODEL)


def _eh_intervalo(espec) -> bool:
    return isinstance(espec, dict) and "low" in espec and "high" in espec


def sortear(trial, espaco: dict, prefixo: str = "") -> dict:
    """Sorteia os valores do espaço de busca. Retorna {"CHAVE.sub": valor} (nomes do Optuna)."""
    params = {}
    for chave, espec in espaco.items():
        nome = f"{prefixo}{chave}"
        if isinstance(espec, list):
            params[nome] = trial.suggest_categorical(nome, espec)
        elif _eh_intervalo(espec):
            extras = {k: v for k, v in espec.items() if k not in ("low", "high")}
            low, high = espec["low"], espec["high"]
            if isinstance(low, int) and isinstance(high, int) and not isinstance(low, bool):
                params[nome] = trial.suggest_int(nome, low, high, **extras)
            else:
                params[nome] = trial.suggest_float(nome, float(low), float(high), **extras)
        elif isinstance(espec, dict):
            params.update(sortear(trial, espec, prefixo=f"{nome}."))
        else:
            raise ValueError(f"Especificação inválida em ESPACO_BUSCA para {nome!r}: {espec!r}")
    return params


def aplicar_params(base: dict, params: dict) -> dict:
    """Sobrepõe {"CHAVE.sub": valor} à configuração base (cópia).

    Toda chave precisa existir em training/config.py (em HIPERPARAMETROS, na entrada de
    MODEL): um nome errado ou de outro modelo falha aqui, no --iniciar, e não no treino.
    """
    c = copy.deepcopy(base)
    for nome, valor in params.items():
        *caminho, folha = nome.split(".")
        alvo = c
        for parte in caminho:
            if parte not in alvo or not isinstance(alvo[parte], dict):
                raise KeyError(f"{nome!r}: {parte!r} não é um dicionário em training/config.py.")
            alvo = alvo[parte]
        if folha not in alvo:
            raise KeyError(f"{nome!r} não existe em training/config.py (modelo {c['MODEL']}).")
        alvo[folha] = valor
    return c


# ---------------------------------------------------------------------------
# Pastas e arquivos
# ---------------------------------------------------------------------------
def pasta_trial(trial_n: int) -> str:
    return os.path.join(scfg.SAIDA_DIR, f"trial_{trial_n:04d}")


def pasta_fold(trial_n: int, fold: int) -> str:
    return os.path.join(pasta_trial(trial_n), f"fold_{fold:02d}")


def _gravar_json(caminho: str, dados: dict) -> None:
    """Grava num arquivo temporário e renomeia: quem lê nunca vê um JSON pela metade."""
    tmp = f"{caminho}.tmp"
    with open(tmp, "w") as f:
        json.dump(dados, f, indent=4, default=lambda obj: obj.__name__)
    os.replace(tmp, caminho)


def _ler_json(caminho: str, padrao=None):
    if not os.path.exists(caminho):
        return padrao
    with open(caminho) as f:
        return json.load(f)


def carregar_estudo() -> optuna.Study:
    os.makedirs(scfg.SAIDA_DIR, exist_ok=True)
    return optuna.create_study(
        study_name=scfg.STUDY_NAME,
        direction="minimize",
        storage=f"sqlite:///{os.path.join(scfg.SAIDA_DIR, 'optuna_study.db')}",
        load_if_exists=True,
    )


# ---------------------------------------------------------------------------
# Treino e avaliação de um fold
# ---------------------------------------------------------------------------
def js_por_camada(js: np.ndarray) -> dict:
    return {nome: float(np.mean(js[inicio:fim + 1])) for nome, inicio, fim in REGIOES_CALORIMETRO}


def treinar_fold(trial_n: int, fold: int, threads: int = None) -> dict:
    """Treina um fold de um trial e grava resultado.json. Retorna o resultado."""
    if threads is not None:
        torch.set_num_threads(threads)

    params = _ler_json(os.path.join(pasta_trial(trial_n), "params.json"))
    if params is None:
        raise FileNotFoundError(f"params.json do trial {trial_n} não existe em {pasta_trial(trial_n)}")
    c = aplicar_params(config_base(), params)

    rings_en = nomr_energy(ler_rings(c))
    train_idx, val_idx = kfold_gan(rings_en.shape[0], c["N_FOLDS"], c["SEED"], fold)

    train_norm, mean_rings, std_rings = Norm_Rings(rings_en[train_idx])
    val_norm = (rings_en[val_idx] - mean_rings) / std_rings
    tensor_x = torch.tensor(train_norm, dtype=torch.float32).unsqueeze(1)
    tensor_val = torch.tensor(val_norm, dtype=torch.float32).unsqueeze(1)

    saida = pasta_fold(trial_n, fold)
    os.makedirs(saida, exist_ok=True)
    _gravar_json(os.path.join(saida, "config.json"), c)
    np.save(os.path.join(saida, "mean_rings.npy"), mean_rings)
    np.save(os.path.join(saida, "std_rings.npy"), std_rings)
    np.save(os.path.join(saida, "val_idx.npy"), val_idx)

    # Mesma semente do fold que em train_kfold
    L.seed_everything(c["SEED"] + fold)
    model = build_model(c, std_rings)

    train_loader = DataLoader(TensorDataset(tensor_x), batch_size=c["BATCH_SIZE"], shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(tensor_val), batch_size=c["VAL_BATCH_SIZE"], shuffle=False)

    trainer = L.Trainer(
        max_epochs=c["MAX_EPOCHS"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=MetricsLogger(saida),
        callbacks=[ModelCheckpoint(dirpath=saida, filename="last", save_top_k=0, save_last=True)],
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # Sintéticos: mesma quantidade do val_idx e mesma semente dos notebooks
    L.seed_everything(SEMENTE_GERACAO)
    fake_norm = gerar_tensores_falsos(model, num_amostras=len(val_idx), z_dim=c["Z_DIM"], device=model.device)
    fake = Denorm_Rings(fake_norm, mean_rings, std_rings)
    real = rings_en[val_idx]

    js = np.asarray(calcular_js(real, fake), dtype=float)
    np.save(os.path.join(saida, "js_por_anel.npy"), js)

    resultado = {
        "trial": trial_n,
        "fold": fold,
        "js_media": float(js.mean()),
        "js_camadas": js_por_camada(js),
        "n_val": int(len(val_idx)),
    }
    if not np.isfinite(resultado["js_media"]):
        raise RuntimeError(f"Trial {trial_n}, fold {fold}: JS não finita ({resultado['js_media']}).")
    _gravar_json(os.path.join(saida, "resultado.json"), resultado)
    print(f"Trial {trial_n} fold {fold:02d}: JS média = {resultado['js_media']:.5f} → {saida}")
    return resultado


# ---------------------------------------------------------------------------
# Trial: abrir, juntar e encerrar
# ---------------------------------------------------------------------------
def abrir_trial(study: optuna.Study) -> int:
    """ask + grava params.json. Retorna o número do trial."""
    trial = study.ask()
    params = sortear(trial, scfg.ESPACO_BUSCA)
    aplicar_params(config_base(), params)  # falha já aqui se alguma chave não existir
    os.makedirs(pasta_trial(trial.number), exist_ok=True)
    _gravar_json(os.path.join(pasta_trial(trial.number), "params.json"), params)
    print(f"Trial {trial.number} aberto: {params}")
    return trial.number


def folds_faltando(trial_n: int, n_folds: int) -> list:
    return [f for f in range(n_folds)
            if not os.path.exists(os.path.join(pasta_fold(trial_n, f), "resultado.json"))]


def encerrar_trial(study: optuna.Study, trial_n: int, n_folds: int) -> None:
    """Junta os resultados dos folds, grava user_attrs e faz o tell com a média."""
    resultados = [_ler_json(os.path.join(pasta_fold(trial_n, f), "resultado.json")) for f in range(n_folds)]
    js_folds = np.array([r["js_media"] for r in resultados])
    camadas = {nome: float(np.mean([r["js_camadas"][nome] for r in resultados]))
               for nome, _, _ in REGIOES_CALORIMETRO}
    valor = float(js_folds.mean())

    resumo = {
        "js_media": valor,
        "js_desvio_folds": float(js_folds.std(ddof=1)) if n_folds > 1 else 0.0,
        "js_folds": js_folds.tolist(),
        "js_camadas": camadas,
    }
    _gravar_json(os.path.join(pasta_trial(trial_n), "resultado_trial.json"), resumo)

    trial_id = study.trials[trial_n]._trial_id
    trial = optuna.trial.Trial(study, trial_id)
    trial.set_user_attr("js_desvio_folds", resumo["js_desvio_folds"])
    trial.set_user_attr("js_folds", resumo["js_folds"])
    for nome, v in camadas.items():
        trial.set_user_attr(f"js_{nome}", v)
    study.tell(trial_n, valor, skip_if_finished=True)
    print(f"Trial {trial_n} concluído: JS média = {valor:.5f} ± {resumo['js_desvio_folds']:.5f}")


def falhar_trial(study: optuna.Study, trial_n: int, faltando: list) -> None:
    study.tell(trial_n, state=optuna.trial.TrialState.FAIL, skip_if_finished=True)
    print(f"Trial {trial_n} marcado como FAIL: folds sem resultado após "
          f"{scfg.MAX_TENTATIVAS} tentativas: {faltando}")


def n_concluidos(study: optuna.Study) -> int:
    estados = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.FAIL)
    return len(study.get_trials(deepcopy=False, states=estados))


def _contar_tentativa(trial_n: int) -> int:
    """Soma uma tentativa ao trial e retorna o total."""
    caminho = os.path.join(pasta_trial(trial_n), "tentativas.json")
    n = _ler_json(caminho, {"tentativas": 0})["tentativas"] + 1
    _gravar_json(caminho, {"tentativas": n})
    return n


def _tentativas(trial_n: int) -> int:
    return _ler_json(os.path.join(pasta_trial(trial_n), "tentativas.json"), {"tentativas": 0})["tentativas"]


# ---------------------------------------------------------------------------
# SLURM
# ---------------------------------------------------------------------------
def _sbatch(*args) -> str:
    saida = subprocess.run(["sbatch", "--parsable", *args], check=True, capture_output=True, text=True)
    return saida.stdout.strip().split(";")[0]


def submeter(trial_n: int, folds: list) -> None:
    """Array com os folds + job fechar que roda quando o array terminar (com ou sem falha)."""
    n = _contar_tentativa(trial_n)
    array = ",".join(str(f) for f in folds) + f"%{scfg.N_PARALELO}"
    job_folds = _sbatch(f"--array={array}", SCRIPT_FOLDS, str(trial_n))
    job_fechar = _sbatch(f"--dependency=afterany:{job_folds}", SCRIPT_FECHAR, str(trial_n))
    print(f"Trial {trial_n} (tentativa {n}/{scfg.MAX_TENTATIVAS}): folds {folds} → job {job_folds}, "
          f"fechar → job {job_fechar}")


def iniciar() -> None:
    study = carregar_estudo()
    rodando = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,))
    if rodando:
        print(f"Atenção: trials ainda RUNNING no estudo: {[t.number for t in rodando]}. "
              "Se a cadeia deles parou, retome com --fechar --trial N.")
    if n_concluidos(study) >= scfg.N_TRIALS:
        print(f"O estudo já tem {scfg.N_TRIALS} trials concluídos. Aumente N_TRIALS para continuar.")
        return
    trial_n = abrir_trial(study)
    submeter(trial_n, list(range(config_base()["N_FOLDS"])))


def fechar(trial_n: int) -> None:
    study = carregar_estudo()
    n_folds = config_base()["N_FOLDS"]
    estado = study.trials[trial_n].state
    if estado.is_finished():
        print(f"Trial {trial_n} já está {estado.name}; nada a fazer.")
        return

    faltando = folds_faltando(trial_n, n_folds)
    if faltando:
        if _tentativas(trial_n) < scfg.MAX_TENTATIVAS:
            print(f"Trial {trial_n}: folds sem resultado {faltando}; reenviando.")
            submeter(trial_n, faltando)
            return
        falhar_trial(study, trial_n, faltando)
    else:
        encerrar_trial(study, trial_n, n_folds)

    if n_concluidos(study) >= scfg.N_TRIALS:
        print(f"\nBusca concluída ({scfg.N_TRIALS} trials).")
        _imprimir_melhor(study)
        return
    proximo = abrir_trial(study)
    submeter(proximo, list(range(n_folds)))


# ---------------------------------------------------------------------------
# CPU Large: tudo num único job
# ---------------------------------------------------------------------------
def _treinar_fold_seguro(trial_n: int, fold: int) -> tuple:
    try:
        treinar_fold(trial_n, fold, threads=scfg.THREADS_POR_PROCESSO)
        return fold, None
    except Exception as e:  # o erro de um fold não derruba os outros
        return fold, repr(e)


def local() -> None:
    study = carregar_estudo()
    n_folds = config_base()["N_FOLDS"]
    contexto = mp.get_context("spawn")  # fork com torch/Lightning carregados é instável

    while n_concluidos(study) < scfg.N_TRIALS:
        # Retoma um trial que ficou RUNNING (job anterior interrompido) antes de abrir outro
        rodando = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,))
        trial_n = rodando[0].number if rodando else abrir_trial(study)

        faltando = folds_faltando(trial_n, n_folds)
        while faltando and _tentativas(trial_n) < scfg.MAX_TENTATIVAS:
            n = _contar_tentativa(trial_n)
            print(f"Trial {trial_n} (tentativa {n}/{scfg.MAX_TENTATIVAS}): folds {faltando}")
            with ProcessPoolExecutor(max_workers=scfg.N_PROCESSOS, mp_context=contexto) as pool:
                for fold, erro in pool.map(_treinar_fold_seguro, [trial_n] * len(faltando), faltando):
                    if erro:
                        print(f"  Trial {trial_n} fold {fold:02d} falhou: {erro}")
            faltando = folds_faltando(trial_n, n_folds)

        if faltando:
            falhar_trial(study, trial_n, faltando)
        else:
            encerrar_trial(study, trial_n, n_folds)

    _imprimir_melhor(study)


def _imprimir_melhor(study: optuna.Study) -> None:
    completos = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    if not completos:
        print("Nenhum trial concluído com sucesso.")
        return
    print("\n--- MELHOR RESULTADO ---")
    print(f"Trial {study.best_trial.number}: JS média = {study.best_value:.5f}")
    print("Hiperparâmetros:", study.best_params)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--iniciar", action="store_true", help="Cria o estudo e lança o primeiro trial no SLURM.")
    modo.add_argument("--fold", type=int, help="Treina este fold do trial --trial.")
    modo.add_argument("--fechar", action="store_true", help="Junta o trial --trial e lança o próximo.")
    modo.add_argument("--local", action="store_true", help="CPU Large: todos os trials neste processo.")
    parser.add_argument("--trial", type=int, help="Número do trial (com --fold e --fechar).")
    args = parser.parse_args()

    if (args.fold is not None or args.fechar) and args.trial is None:
        parser.error("--fold e --fechar precisam de --trial.")

    if args.iniciar:
        iniciar()
    elif args.fold is not None:
        treinar_fold(args.trial, args.fold)
    elif args.fechar:
        fechar(args.trial)
    else:
        local()
