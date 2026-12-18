from .WGAN import WGAN_GP,Critic, Generator,init_weights
from .R3GAN import R3GAN
from .BVAE import BVAE, Encoder
from .base import GeneratorBase, WGAN_GP_Base, R3GAN_Base, BVAE_Base
from .coordconv import GeneratorCoord, CriticCoord, EncoderCoord
from .soft import GeneratorCoordSoft
from .mascara import GeneratorCoordMask, GeneratorCoordSoftMask
from .soft_mult import GeneratorCoordSoftMult
from .multihead import GeneratorCoordMultihead, GeneratorCoordMultiheadMask, GeneratorCoordMultiheadSoftMask
from .critico_mlp import CriticCoordMLP, CriticCoordMLPSomas
from .zero_inflado import GeneratorCoordMaskZI, BVAE_ZI, GeneratorCoordMaskZIGAN, WGAN_GP_ZI, R3GAN_ZI
# nome do modelo (training/config.py: MODEL) -> (LightningModule, Generator, Critic)
# No BVAE a tripla é (LightningModule, decoder, encoder).
MODELOS = {
    "WGAN_GP": (WGAN_GP, Generator, Critic),
    "R3GAN": (R3GAN, Generator, Critic),
    "BVAE": (BVAE, Generator, Encoder),
    # Baseline 4b (PLANO.md): GeneratorBase, EMA nos GANs e z de validação fixo
    "WGAN_GP_Base": (WGAN_GP_Base, GeneratorBase, Critic),
    "R3GAN_Base": (R3GAN_Base, GeneratorBase, Critic),
    "BVAE_Base": (BVAE_Base, GeneratorBase, Encoder),
    # CoordConv (PLANO.md, seção 6): baseline 4b + canais de posição fixos nas redes
    "WGAN_GP_Coord": (WGAN_GP_Base, GeneratorCoord, CriticCoord),
    "R3GAN_Coord": (R3GAN_Base, GeneratorCoord, CriticCoord),
    "BVAE_Coord": (BVAE_Base, GeneratorCoord, EncoderCoord),
    # Soft sobre a v2 (PLANO.md, seção 7): Coord + projeção de energia na saída do G/decoder
    "WGAN_GP_Coord_Soft": (WGAN_GP_Base, GeneratorCoordSoft, CriticCoord),
    "R3GAN_Coord_Soft": (R3GAN_Base, GeneratorCoordSoft, CriticCoord),
    "BVAE_Coord_Soft": (BVAE_Base, GeneratorCoordSoft, EncoderCoord),
    # Máscara de anéis constantes sobre a v2 (PLANO.md, seção 7): Coord + anéis com std = 0 fixados
    "WGAN_GP_Coord_Mask": (WGAN_GP_Base, GeneratorCoordMask, CriticCoord),
    "R3GAN_Coord_Mask": (R3GAN_Base, GeneratorCoordMask, CriticCoord),
    "BVAE_Coord_Mask": (BVAE_Base, GeneratorCoordMask, EncoderCoord),
    # V4 (PLANO.md, seção 4): Coord + Soft aditivo + máscara (soma exatamente 1)
    "WGAN_GP_Coord_Soft_Mask": (WGAN_GP_Base, GeneratorCoordSoftMask, CriticCoord),
    "R3GAN_Coord_Soft_Mask": (R3GAN_Base, GeneratorCoordSoftMask, CriticCoord),
    "BVAE_Coord_Soft_Mask": (BVAE_Base, GeneratorCoordSoftMask, EncoderCoord),
    # V5 (PLANO.md, seção 4): Coord + máscara + Soft multiplicativo (evento dividido pela soma dentro do G)
    "WGAN_GP_Coord_SoftMult_Mask": (WGAN_GP_Base, GeneratorCoordSoftMult, CriticCoord),
    "R3GAN_Coord_SoftMult_Mask": (R3GAN_Base, GeneratorCoordSoftMult, CriticCoord),
    "BVAE_Coord_SoftMult_Mask": (BVAE_Base, GeneratorCoordSoftMult, EncoderCoord),
    # 7 cabeças isoladas (PLANO.md, seção 7): V1 + 7 cabeças. Pastas Kfold_<MODELO>_multihead
    "WGAN_GP_multihead": (WGAN_GP_Base, GeneratorCoordMultihead, CriticCoord),
    "R3GAN_multihead": (R3GAN_Base, GeneratorCoordMultihead, CriticCoord),
    "BVAE_multihead": (BVAE_Base, GeneratorCoordMultihead, EncoderCoord),
    # V7 (PLANO.md, seção 4): referência + 7 cabeças; GANs sobre a V3 (máscara), β-VAE sobre a V4 (Soft + máscara)
    "WGAN_GP_V7": (WGAN_GP_Base, GeneratorCoordMultiheadMask, CriticCoord),
    "R3GAN_V7": (R3GAN_Base, GeneratorCoordMultiheadMask, CriticCoord),
    "BVAE_V7": (BVAE_Base, GeneratorCoordMultiheadSoftMask, EncoderCoord),
    # V8a / V8b (etapa2.md, Fase 1a): referência de cada GAN com o crítico não aditivo (MLP 896 → 32 → 1;
    # V8b com as 7 somas de energia por camada na entrada do MLP). WGAN-GP sobre a V3, R3GAN sobre a V7.
    "WGAN_GP_V8a": (WGAN_GP_Base, GeneratorCoordMask, CriticCoordMLP),
    "WGAN_GP_V8b": (WGAN_GP_Base, GeneratorCoordMask, CriticCoordMLPSomas),
    "R3GAN_V8a": (R3GAN_Base, GeneratorCoordMultiheadMask, CriticCoordMLP),
    "R3GAN_V8b": (R3GAN_Base, GeneratorCoordMultiheadMask, CriticCoordMLPSomas),
    # V10-VAE (etapa2.md, Fase 1d): V3 do β-VAE + zero-inflated (hurdle) nos anéis com ≥ 5% de zeros
    "BVAE_V10": (BVAE_ZI, GeneratorCoordMaskZI, EncoderCoord),
    # V10 nas GANs (etapa2.md, Fase 2): V3 + zero-inflated (Gumbel-sigmoide straight-through), mesmo conjunto Z
    "WGAN_GP_V10": (WGAN_GP_ZI, GeneratorCoordMaskZIGAN, CriticCoord),
    "R3GAN_V10": (R3GAN_ZI, GeneratorCoordMaskZIGAN, CriticCoord)}

__all__ = [
    "WGAN_GP",
    "R3GAN",
    "BVAE",
    "WGAN_GP_Base",
    "R3GAN_Base",
    "BVAE_Base",
    "Encoder",
    "Critic",
    "Generator",
    "MODELOS",
    "init_weights",
]
