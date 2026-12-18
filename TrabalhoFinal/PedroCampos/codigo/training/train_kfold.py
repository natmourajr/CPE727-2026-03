"""
Treinamento K-Fold da WGAN-GP.

Uso:
    # Todos os folds em sequência, no mesmo job
    python -m training.train_kfold --regiao et2_eta2 --target 1 --nome Kfold_R3GAN_crack

    # Um único fold (para rodar cada fold em um job separado; ver scripts/submit_kfold_array.sh)
    python -m training.train_kfold --regiao et2_eta2 --target 1 --nome Kfold_R3GAN_crack --fold 3

Para cada fold:
  - Os stats de normalização dos aneis (mean/std) são calculados SOMENTE nos dados de treino,
    evitando vazamento de dados.
  - O DataLoader é alimentado diretamente no trainer.fit(), sem DataModule intermediário.
  - Apenas o checkpoint final (last.ckpt) é salvo — sem checkpoints intermediários.
  - Ao lado do checkpoint ficam: a configuração do treino (config.json), as métricas
    por época (metrics.csv) e os stats de normalização (mean_rings.npy / std_rings.npy).
  - Nome, região e target vêm da linha de comando; o resto da configuração, de
    training/config.py. Tudo é gravado em config.json.
  - Seleção: target 1 = elétrons que passam no lhtight; target 0 = jets que falham
    no lhvloose (utils.coluna_lh).
  - A divisão dos folds depende apenas de SEED, e cada fold é treinado com
    a semente SEED + fold_idx. Assim o resultado de um fold é o mesmo rodando todos
    em sequência ou cada um em seu próprio job.

"""

import argparse
import os
import numpy as np
import torch
import pytorch_lightning as L
import config as cfg

from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import TensorDataset, DataLoader
from data_handler import nomr_energy, Norm_Rings
from training.run_config import montar_config, ler_rings, save_config, build_model, MetricsLogger, adicionar_args_treino
from training.split import kfold_gan


class CheckpointEpocas(L.Callback):
    """Salva epoca_<N>.ckpt no fim das épocas N listadas (N contado a partir de 1), como o last.ckpt
    (nas GANs, com a cópia EMA; a análise carrega o EMA no lugar do gerador)."""

    def __init__(self, dirpath, epocas):
        self.dirpath, self.epocas = dirpath, set(int(e) for e in epocas)

    def on_train_epoch_end(self, trainer, pl_module):
        n = trainer.current_epoch + 1
        if n in self.epocas:
            trainer.save_checkpoint(os.path.join(self.dirpath, f"epoca_{n:03d}.ckpt"))


# ---------------------------------------------------------------------------
# Função de treino de um único fold
# ---------------------------------------------------------------------------
def train_fold(
    c: dict,
    fold_idx: int,
    train_tensor: torch.Tensor,
    val_tensor: torch.Tensor,
    mean_rings: np.ndarray,
    std_rings: np.ndarray,
    val_idx: np.ndarray,
    dados_treino: np.ndarray = None,
) -> None:
    """Instancia e treina um modelo WGAN-GP para um fold específico."""

    # Semente própria do fold: independe de quais folds rodaram antes neste processo
    semente = c.get("SEED_TREINO")  # config.json antigos não têm a chave
    L.seed_everything((c["SEED"] if semente is None else semente) + fold_idx)

    model = build_model(c, std_rings, mean_rings, dados_treino=dados_treino)
    # Conjunto Z do zero-inflated (V10), por fold, no config.json
    rede = model.decoder if hasattr(model, "decoder") else model.generator
    if hasattr(rede, "lista_Z"):
        c["CONJUNTO_Z"] = rede.lista_Z()

    dataset = TensorDataset(train_tensor)
    train_loader = DataLoader(
        dataset,
        batch_size=c["BATCH_SIZE"],
        shuffle=True,
        drop_last=True
    )
    val_loader = DataLoader(TensorDataset(val_tensor), batch_size=c["VAL_BATCH_SIZE"], shuffle=False)

    fold_name = f"{c['TRAIN_NAME']}/fold_{fold_idx:02d}"

    checkpoint_dir = os.path.join(cfg.CHECKPOINTS_DIR, fold_name, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Configuração e stats de normalização salvos antes do treino, junto ao checkpoint
    save_config(checkpoint_dir, c)
    np.save(os.path.join(checkpoint_dir, "mean_rings.npy"), mean_rings)
    np.save(os.path.join(checkpoint_dir, "std_rings.npy"), std_rings)
    # Índices de validação, para a análise reconstruir a validação do fold sem refazer o split
    np.save(os.path.join(checkpoint_dir, "val_idx.npy"), val_idx)

    # Apenas o checkpoint final — sem every_n_epochs
    checkpoint_cb = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="last",
        save_top_k=0,
        save_last=True,
    )

    trainer = L.Trainer(
        max_epochs=c["MAX_EPOCHS"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=MetricsLogger(checkpoint_dir),
        callbacks=[checkpoint_cb] + ([CheckpointEpocas(checkpoint_dir, c["CHECKPOINT_EPOCAS"])]
                                     if c.get("CHECKPOINT_EPOCAS") else []),
        enable_progress_bar=True,
        enable_model_summary=(fold_idx == 0),
    )

    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    print(f"  Fold {fold_idx:02d} concluído → {checkpoint_dir}/last.ckpt")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(regiao: str, target: int, nome: str, fold: int | None = None, model: str | None = None,
         overrides=None) -> None:
    c = montar_config(regiao, target, nome, model=model, overrides=overrides)
    n_folds = c["N_FOLDS"]

    if fold is None:
        folds = range(n_folds)
    elif 0 <= fold < n_folds:
        folds = [fold]
    else:
        raise ValueError(f"--fold deve estar entre 0 e {n_folds - 1}, recebido: {fold}")

    # Carrega dados brutos uma única vez
    print("Carregando dados...")
    print(f"  {nome}: região {regiao} ({c['MIN_ET']:.0f} <= E_T < {c['MAX_ET']:.0f} MeV, "
          f"{c['MIN_ETA']} <= |eta| < {c['MAX_ETA']}), target {target}, {c['CONTAINER_LH_COL']}")
    rings_raw = ler_rings(c)

    # Normalização de energia (dividir pela soma total) antes do split
    rings_en = nomr_energy(rings_raw)
    n_samples = rings_en.shape[0]
    print(f"Total de amostras: {n_samples}")

    for fold_idx in folds:
        print(f"\n{'=' * 60}")
        print(f"  Fold {fold_idx + 1}/{n_folds}")
        print(f"{'=' * 60}")

        # KFold do sklearn com semente fixa (mesma divisão em qualquer job).
        # Validação: usada apenas para a métrica val_js_mean.
        train_idx, val_idx = kfold_gan(n_samples, n_folds, c["SEED"], fold_idx)

        print(f"  Treino: {len(train_idx)} amostras  |  Validação: {len(val_idx)} amostras")

        train_data = rings_en[train_idx]

        # Stats de normalização calculados APENAS no treino (sem vazamento)
        if c["PADRONIZAR"]:
            train_norm, mean_rings, std_rings = Norm_Rings(train_data)
        else:
            # Sem z-score: identidade (Denorm_Rings e a análise seguem valendo)
            mean_rings = np.zeros(train_data.shape[1])
            std_rings = np.ones(train_data.shape[1])
            train_norm = train_data

        # Converte para tensor no formato (N, 1, 100)
        tensor_x = torch.tensor(train_norm, dtype=torch.float32).unsqueeze(1)

        # Validação normalizada com os stats do treino
        val_norm = (rings_en[val_idx] - mean_rings) / std_rings
        tensor_val = torch.tensor(val_norm, dtype=torch.float32).unsqueeze(1)

        train_fold(c, fold_idx, tensor_x, tensor_val, mean_rings, std_rings, val_idx, dados_treino=train_data)

    print("\nTreinamento K-Fold concluído!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    adicionar_args_treino(parser)
    parser.add_argument("--fold", type=int, default=None,
                        help="Treina apenas este fold (0 a N_FOLDS - 1). Sem este argumento, treina todos.")
    args = parser.parse_args()

    main(args.regiao, args.target, args.nome, fold=args.fold, model=args.model, overrides=args.overrides)
