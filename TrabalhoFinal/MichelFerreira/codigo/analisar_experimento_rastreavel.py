"""Analyze saved repeated holdout runs without fitting models."""
import os
os.environ["OMP_NUM_THREADS"]="4"
os.environ["OPENBLAS_NUM_THREADS"]="4"
os.environ["MKL_NUM_THREADS"]="4"
import csv,json,itertools,html
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent/"resultados"/"experimento_rastreavel_v1"
OUT=ROOT/"analise"
OUT.mkdir(exist_ok=True)
NAMES=("xgboost","cnn","lstm","autoencoder_linear","autoencoder_mlp","transformer")
LABELS=("XGBoost","CNN","LSTM","AE linear","AE MLP","Transformer")
SEEDS=(42,43,44,45,46)
B=10000
rng=np.random.default_rng(20261219)

def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def read(path):return json.loads(path.read_text(encoding="utf-8"))
def dump(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
def holm(p):
    p=np.asarray(p,dtype=float); order=np.argsort(p); out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out
def ci(x):return list(map(float,np.percentile(x,[2.5,97.5])))
def metric_arrays(err):
    return np.stack((np.sqrt(np.mean(err**2,axis=-1)),np.mean(np.abs(err),axis=-1),
                     np.sum(np.expm1(np.where(err<0,-err/13,err/10)),axis=-1)),axis=-1)
def main():
    reports={}; errors={}; rows=[]; meta=[]
    for name,label in zip(NAMES,LABELS):
        reports[name]=[]
        for seed in SEEDS:
            folder=ROOT/f"split_{seed}"/name
            if not (folder/"complete.json").exists():raise RuntimeError(f"Execução incompleta: {folder}")
            report=read(folder/"metrics.json"); reports[name].append(report)
            with np.load(folder/"predictions.npz") as p:
                ids=p["test_engine"]; y=p["test_true"]; order=np.argsort(ids)
                ids,y=ids[order],y[order]
                if not meta:meta=[ids.copy(),y.copy()]
                assert np.array_equal(ids,meta[0]) and np.allclose(y,meta[1])
                errors.setdefault(name,[]).append(p["test_error"][order])
            for split,m in report["metrics"].items():
                rows.append(dict(model=name,seed=seed,split=split,**m,
                                 training_seconds=report["training"]["seconds"],
                                 training_minutes=report["training"]["seconds"]/60))
    write_csv(OUT/"metricas_por_divisao.csv",rows)
    summary=[]
    for name in NAMES:
        for split in ("train","validation","test"):
            subset=[r for r in rows if r["model"]==name and r["split"]==split]
            row=dict(model=name,split=split,n_splits=len(subset))
            for field in ("rmse","mae","score","score_per_sample","under_n","over_n","under_score",
                          "over_score","training_seconds","training_minutes"):
                values=[r[field] for r in subset]
                row[field+"_mean"]=float(np.mean(values)); row[field+"_sd"]=float(np.std(values,ddof=1))
            summary.append(row)
    write_csv(OUT/"resumo_metricas.csv",summary)
    err=np.stack([errors[n] for n in NAMES]).astype(np.float64)
    assert err.shape==(6,5,100)
    observed=metric_arrays(err).mean(axis=1)
    # Shared resampling indices preserve the engine pairing across all splits and models.
    boot=np.empty((6,B,3)); sq=err**2; ab=np.abs(err)
    pen=np.expm1(np.where(err<0,-err/13,err/10))
    for start in range(0,B,200):
        count=min(200,B-start)
        idx=rng.integers(0,100,size=(count,100))
        boot[:,start:start+count,0]=np.sqrt(sq[:,:,idx].mean(axis=-1)).mean(axis=1)
        boot[:,start:start+count,1]=ab[:,:,idx].mean(axis=-1).mean(axis=1)
        boot[:,start:start+count,2]=pen[:,:,idx].sum(axis=-1).mean(axis=1)
    intervals=[]
    for i,n in enumerate(NAMES):
        for j,metric in enumerate(("rmse","mae","score")):
            lo,hi=ci(boot[i,:,j])
            intervals.append(dict(model=n,metric=metric,estimate=float(observed[i,j]),ci_low=lo,ci_high=hi))
    write_csv(OUT/"ic_teste_por_modelo.csv",intervals)
    pairs=[]
    for i,j in itertools.combinations(range(6),2):
        # Under the paired exchangeability null, swap the complete five-run vector per engine.
        diff=sq[j]-sq[i]
        suma=sq[i].sum(axis=1); sumb=sq[j].sum(axis=1)
        obs=float(observed[i,0]-observed[j,0]); extreme=0
        for start in range(0,B,500):
            count=min(500,B-start)
            mask=rng.integers(0,2,size=(count,100)).astype(float)
            change=mask@diff.T
            stat=(np.sqrt(np.maximum(suma+change,0)/100)-
                  np.sqrt(np.maximum(sumb-change,0)/100)).mean(axis=1)
            extreme+=int(np.sum(np.abs(stat)>=abs(obs)-1e-12))
        p=(extreme+1)/(B+1)
        lo,hi=ci(boot[i,:,0]-boot[j,:,0])
        # Corrected resampled t on paired validation RMSE, exploratory only.
        delta=np.array([reports[NAMES[i]][k]["metrics"]["validation"]["rmse"]-
                        reports[NAMES[j]][k]["metrics"]["validation"]["rmse"] for k in range(5)])
        variance=float(delta.var(ddof=1)); mean=float(delta.mean())
        se=np.sqrt((1/5+20/80)*variance)
        pt=float(2*student_t.sf(abs(mean/se),df=4)) if se>0 else (1. if mean==0 else 0.)
        pairs.append(dict(model_a=NAMES[i],model_b=NAMES[j],test_rmse_difference=obs,
                          test_ci_low=lo,test_ci_high=hi,test_permutation_p=p,
                          validation_rmse_difference=mean,validation_corrected_t_p=pt))
    hp=holm([r["test_permutation_p"] for r in pairs])
    hv=holm([r["validation_corrected_t_p"] for r in pairs])
    for r,p,v in zip(pairs,hp,hv):
        r["test_holm_p"]=float(p);r["validation_holm_p_exploratory"]=float(v)
    write_csv(OUT/"comparacoes_pareadas_rmse.csv",pairs)
    dump(OUT/"metodologia.json",dict(bootstrap_resamples=B,permutations=B,alpha=.05,
         primary="Média do RMSE das cinco divisões no teste oficial",
         bootstrap="Reamostragem pareada de motores, preservando as cinco previsões; IC percentil condicional aos modelos ajustados.",
         permutation="Troca do vetor de cinco erros de cada motor entre duas técnicas sob permutabilidade; teste bilateral.",
         multiplicity="Holm em 15 pares de RMSE do teste; família separada para validação exploratória.",
         validation="t corrigido de reamostragem, variância (1/5+20/80)*s², 4 graus de liberdade. Aproximação com divisões sobrepostas e seleção na validação.",
         train="Descritivo. Métricas por janela com alvo limitado a 125 em treino/validação; teste usa RUL oficial sem teto.",
         caveat="Teste oficial já consultado anteriormente. Inferência condicional aos modelos e à hipótese de independência entre motores; não inclui toda a incerteza de retreinamento. ICs marginais sem ajuste simultâneo."))
    # Per-split learning curves.
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    colors=plt.cm.tab10(np.arange(5))
    for ax,name,label in zip(axes.flat,NAMES,LABELS):
        for k,seed in enumerate(SEEDS):
            root=ROOT/f"split_{seed}"
            if name=="xgboost":
                h=read(root/name/"history.json")
                tr=h["validation_0"]["rmse"];va=h["validation_1"]["rmse"]
            else:
                path=(root/"autoencoder_pretraining"/"history.json" if name=="autoencoder_linear"
                      else root/name/"head"/"history.json" if name=="autoencoder_mlp"
                      else root/name/"history.json")
                h=read(path);tr=[v["train_mse"] for v in h];va=[v["validation_mse"] for v in h]
            x=np.arange(1,len(tr)+1)
            ax.plot(x,tr,color=colors[k],alpha=.7,linewidth=1,label=str(seed))
            ax.plot(x,va,color=colors[k],linestyle="--",linewidth=1.2)
        title=label+(" · reconstrução" if name=="autoencoder_linear" else " · cabeça" if name=="autoencoder_mlp" else "")
        ax.set_title(title);ax.set_xlabel("Rodada" if name=="xgboost" else "Época")
        ax.set_ylabel("RMSE" if name=="xgboost" else "MSE padronizado" if name=="autoencoder_mlp" else "MSE")
        ax.set_yscale("log");ax.grid(alpha=.2)
    axes.flat[0].legend(title="Divisão",fontsize=8)
    fig.suptitle("Treino contínuo · validação tracejada")
    fig.savefig(OUT/"curvas_treinamento.png",dpi=180);fig.savefig(OUT/"curvas_treinamento.pdf");plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    scores=metric_arrays(err)
    for j,(ax,title) in enumerate(zip(axes,("RMSE","MAE","Score NASA"))):
        ax.boxplot([scores[i,:,j] for i in range(6)],tick_labels=LABELS)
        ax.tick_params(axis="x",rotation=35);ax.set_title(title);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Teste oficial · variação entre cinco divisões")
    fig.savefig(OUT/"metricas_teste.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    for ax,name,label,e in zip(axes.flat,NAMES,LABELS,err):
        ax.boxplot(list(e),tick_labels=list(map(str,SEEDS)))
        ax.axhline(0,color="gray",linestyle="--");ax.set_title(label)
        ax.set_xlabel("Divisão");ax.set_ylabel("Erro assinado (ciclos)");ax.grid(axis="y",alpha=.2)
    fig.savefig(OUT/"erros_por_motor.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8),constrained_layout=True)
    under=(pen*(err<0)).sum(axis=-1).mean(axis=1)
    over=(pen*(err>0)).sum(axis=-1).mean(axis=1)
    x=np.arange(6)
    ax.bar(x,under,label="Subestimação");ax.bar(x,over,bottom=under,label="Superestimação")
    ax.set_xticks(x,LABELS,rotation=20);ax.set_ylabel("Score NASA médio");ax.legend()
    fig.savefig(OUT/"score_por_direcao.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    for i,n in enumerate(NAMES):
        times=[r["training"]["seconds"] for r in reports[n]]
        ax.errorbar(np.mean(times),observed[i,0],xerr=np.std(times,ddof=1),
                    yerr=np.std(scores[i,:,0],ddof=1),fmt="o",capsize=3)
        ax.annotate(LABELS[i],(np.mean(times),observed[i,0]),xytext=(5,5),textcoords="offset points")
    ax.set_xscale("log");ax.set_xlabel("Tempo de treino (s, escala log)")
    ax.set_ylabel("RMSE no teste");ax.grid(alpha=.2)
    fig.savefig(OUT/"precisao_custo.png",dpi=180);plt.close(fig)
    ranked=sorted(range(6),key=lambda i:observed[i,0])
    lines=["# Resultados do experimento","","RMSE médio no teste oficial, menor é melhor.",""]
    for i in ranked:
        lo,hi=ci(boot[i,:,0])
        lines.append(f"- {LABELS[i]}: {observed[i,0]:.2f} (IC pareado por motor {lo:.2f}–{hi:.2f}).")
    winner=NAMES[ranked[0]]
    significant=[]
    for p in pairs:
        if winner in (p["model_a"],p["model_b"]) and p["test_holm_p"]<.05:
            significant.append(p["model_b"] if p["model_a"]==winner else p["model_a"])
    lines+=["",f"Menor RMSE observado: {LABELS[ranked[0]]}.",
            "Diferenças com p ajustado < 0,05 frente a: "+(", ".join(significant) if significant else "nenhuma técnica")+".",
            "Consulte os pares e as hipóteses em comparacoes_pareadas_rmse.csv e metodologia.json.",
            "Os intervalos são condicionais aos modelos ajustados; não representam toda a incerteza de retreinamento."]
    (OUT/"leia_resultados.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines),flush=True)
if __name__=="__main__":main()
