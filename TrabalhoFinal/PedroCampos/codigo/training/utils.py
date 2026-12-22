"""
Utilitários de treino usados pela configuração em training/config.py.
"""

import math


def lr_lambda_constante_depois_cosseno(base_lr, n_const=100, n_cos=100, eta_min=1e-6):
    """
    Fator multiplicativo para LambdaLR: LR constante nas primeiras n_const épocas e,
    depois, a mesma curva do CosineAnnealingLR(T_max=n_cos, eta_min=eta_min).

    O nome da função interna é gravado em config.json como scheduler.
    """
    def constante_depois_cosseno(epoch):
        if epoch < n_const:
            return 1.0
        t = (epoch - n_const) / n_cos
        lr = eta_min + (base_lr - eta_min) * 0.5 * (1 + math.cos(math.pi * t))
        return lr / base_lr
    return constante_depois_cosseno
