"""
Treinamento da WGAN-GP em um único fold.

Uso:
    python -m training.train --regiao et2_eta2 --target 1 --nome Kfold_R3GAN_crack

Nome, região e target vêm da linha de comando; o resto (incluindo TARGET_FOLD), de
training/config.py. Ao lado do checkpoint
ficam: a configuração (config.json), as métricas por época (metrics.csv) e os stats
de normalização (mean_rings.npy / std_rings.npy).
"""

import os
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import pytorch_lightning as L
import argparse
import config as cfg
from pytorch_lightning.callbacks import ModelCheckpoint
from data_handler import nomr_energy, Norm_Rings
from training.run_config import montar_config, ler_rings, save_config, build_model, MetricsLogger, adicionar_args_treino
from training.split import kfold_gan


def main(c: dict):
    n_folds = c["N_FOLDS"]
    target_fold = c["TARGET_FOLD"]

    # 1. Carregamento dos dados brutos
    print("Carregando dados...")
    rings_raw = ler_rings(c)

    # 2. Normalização por soma de energia
    rings_en = nomr_energy(rings_raw)
    n_samples = rings_en.shape[0]
    print(f"Total de amostras: {n_samples}")

    # 3. Divisão do fold especificado
    train_idx, val_idx = kfold_gan(n_samples, n_folds, c["SEED"], target_fold)

    print(f"Treinando no Fold {target_fold}:")
    print(f"  Treino: {len(train_idx)} amostras | Validação: {len(val_idx)} amostras")

    # 4. Normalização calculada EXCLUSIVAMENTE nos dados de treino do fold
    train_data = rings_en[train_idx]
    train_norm, mean_rings, std_rings = Norm_Rings(train_data)

    # 5. Criação do DataLoader diretamente
    tensor_x = torch.tensor(train_norm, dtype=torch.float32).unsqueeze(1)
    dataset = TensorDataset(tensor_x)
    train_loader = DataLoader(
        dataset,
        batch_size=c["BATCH_SIZE"],
        shuffle=True,
        drop_last=True
    )

    # Validação normalizada com as estatísticas do treino (sem vazamento)
    val_norm = (rings_en[val_idx] - mean_rings) / std_rings
    val_tensor = torch.tensor(val_norm, dtype=torch.float32).unsqueeze(1)
    val_loader = DataLoader(TensorDataset(val_tensor), batch_size=c["VAL_BATCH_SIZE"], shuffle=False)

    # 6. Inicialização do Modelo (redes, otimizadores e schedulers vêm da configuração)
    model = build_model(c, std_rings)

    # 7. Pasta do checkpoint: configuração e stats de normalização salvos antes do treino
    checkpoint_dir = os.path.join(cfg.CHECKPOINTS_DIR, c["TRAIN_NAME"], f"fold_{target_fold:02d}", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    save_config(checkpoint_dir, c)
    np.save(os.path.join(checkpoint_dir, "mean_rings.npy"), mean_rings)
    np.save(os.path.join(checkpoint_dir, "std_rings.npy"), std_rings)
    np.save(os.path.join(checkpoint_dir, "val_idx.npy"), val_idx)

    # 8. Logger e Callbacks (apenas last.ckpt)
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
        callbacks=[checkpoint_cb],
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    # 9. Treinamento
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    print(f"Treino concluído! Checkpoint, configuração e métricas salvos em: {checkpoint_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    adicionar_args_treino(parser)
    args = parser.parse_args()
    c = montar_config(args.regiao, args.target, args.nome, model=args.model)
    L.seed_everything(c["SEED"])
    main(c)
