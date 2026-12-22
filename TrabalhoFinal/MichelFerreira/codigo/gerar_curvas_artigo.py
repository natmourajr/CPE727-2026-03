"""Gera as curvas consolidadas do artigo a partir das sete variantes salvas."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

code=Path(__file__).resolve().parent
base=code/"resultados"/"experimento_rastreavel_v1"
extra=code/"resultados"/"cnn_mlp_v1"
seeds=(42,43,44,45,46)
names=(("xgboost","XGBoost"),("cnn","CNN linear"),("cnn_mlp","CNN + MLP"),
       ("lstm","LSTM"),("autoencoder_linear","Autoencoder linear"),
       ("autoencoder_mlp","Autoencoder MLP"),("transformer","Transformer"))
def history(name,seed):
    root=(extra if name=="cnn_mlp" else base)/f"split_{seed}"
    folder=root/("autoencoder_pretraining" if name=="autoencoder_linear" else name)
    if name=="autoencoder_mlp":folder=folder/"head"
    h=json.loads((folder/"history.json").read_text(encoding="utf-8"))
    if name=="xgboost":return h["validation_0"]["rmse"],h["validation_1"]["rmse"]
    return [v["train_mse"] for v in h],[v["validation_mse"] for v in h]
def main():
    fig,axes=plt.subplots(3,3,figsize=(12,9),constrained_layout=True)
    colors=plt.get_cmap("tab10")(np.arange(5))
    cnn_values=[]
    for ax,(name,title) in zip(axes.flat,names):
        for i,seed in enumerate(seeds):
            tr,va=history(name,seed)
            x=np.arange(1,len(tr)+1)
            ax.plot(x,tr,color=colors[i],linewidth=1.1)
            ax.plot(x,va,color=colors[i],linestyle="--",linewidth=1.3)
            if name in ("cnn","cnn_mlp"):cnn_values.extend(tr);cnn_values.extend(va)
        ax.set_title(title+(" · reconstrução" if name=="autoencoder_linear" else " · cabeça" if name=="autoencoder_mlp" else ""))
        ax.set_xlabel("Rodada" if name=="xgboost" else "Época")
        ax.set_ylabel("RMSE" if name=="xgboost" else "MSE padronizado" if name=="autoencoder_mlp" else "MSE")
        ax.set_yscale("log");ax.grid(alpha=.2)
    lo,hi=min(cnn_values),max(cnn_values)
    for ax in (axes.flat[1],axes.flat[2]):ax.set_ylim(lo*.85,hi*1.15)
    axes.flat[7].axis("off")
    ax=axes.flat[8];ax.axis("off")
    handles=[Line2D([0],[0],color=colors[i],label=str(seed)) for i,seed in enumerate(seeds)]
    handles += [Line2D([0],[0],color="black",linestyle="-",label="Treino"),
                Line2D([0],[0],color="black",linestyle="--",label="Validação")]
    ax.legend(handles=handles,loc="center",title="Divisão e tipo de curva",frameon=False)
    out=code.parent/"latex"/"figuras"/"curvas_consolidadas.png"
    fig.savefig(out,dpi=180);plt.close(fig)
    print(out)
if __name__=="__main__":main()
