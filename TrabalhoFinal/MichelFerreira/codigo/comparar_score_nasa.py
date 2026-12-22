"""Comparação exploratória do Score NASA no teste oficial, sem retreinamento."""
import os
os.environ["OMP_NUM_THREADS"]="4"
os.environ["OPENBLAS_NUM_THREADS"]="4"
import csv,json,itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent/"resultados"/"experimento_rastreavel_v1"
OUT=ROOT/"analise"/"score_nasa"
OUT.mkdir(parents=True,exist_ok=True)
NAMES=("xgboost","cnn","lstm","autoencoder_linear","autoencoder_mlp","transformer")
LABELS=("XGBoost","CNN","LSTM","AE linear","AE MLP","Transformer")
SEEDS=tuple(range(42,47))
B=10000
rng=np.random.default_rng(20261220)

def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def holm(p):
    p=np.array(p);order=np.argsort(p);out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out
def ci(v):return list(map(float,np.percentile(v,[2.5,97.5])))
def main():
    errors=[];scores=[];reference=None;rows=[];engine_rows=[]
    for name in NAMES:
        model_errors=[];model_scores=[]
        for seed in SEEDS:
            folder=ROOT/f"split_{seed}"/name
            with np.load(folder/"predictions.npz") as p:
                order=np.argsort(p["test_engine"])
                ids=p["test_engine"][order]; y=p["test_true"][order]
                pred=p["test_pred"][order].astype(np.float64)
                err=pred-y
                score=np.expm1(np.where(err<0,-err/13,err/10))
                assert np.allclose(score,p["test_score"][order],rtol=1e-7,atol=1e-7)
                if reference is None:reference=(ids.copy(),y.copy())
                assert len(ids)==100 and np.array_equal(ids,reference[0]) and np.allclose(y,reference[1])
                m=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))["metrics"]["test"]
                assert np.isclose(score.sum(),m["score"],rtol=1e-7)
                under=float(score[err<0].sum());over=float(score[err>0].sum())
                rows.append(dict(model=name,seed=seed,score=float(score.sum()),
                    under_n=int((err<0).sum()),over_n=int((err>0).sum()),equal_n=int((err==0).sum()),
                    under_score=under,over_score=over,over_share=over/score.sum(),
                    rmse=float(np.sqrt(np.mean(err**2)))))
                for unit,e,s in zip(ids,err,score):
                    engine_rows.append(dict(model=name,seed=seed,engine=int(unit),
                                            error=float(e),score=float(s)))
                model_errors.append(err);model_scores.append(score)
        errors.append(model_errors);scores.append(model_scores)
    err=np.array(errors);score=np.array(scores)
    assert score.shape==(6,5,100)
    write_csv(OUT/"score_por_divisao.csv",rows)
    write_csv(OUT/"contribuicoes_por_motor.csv",engine_rows)
    totals=score.sum(axis=-1)
    mean_score=totals.mean(axis=1)
    rmse=np.sqrt(np.mean(err**2,axis=-1)).mean(axis=1)
    # One shared draw per engine, retaining every model and all five runs.
    boot=np.empty((6,B))
    mean_engine_score=score.mean(axis=1)
    for start in range(0,B,250):
        n=min(250,B-start);idx=rng.integers(0,100,size=(n,100))
        boot[:,start:start+n]=mean_engine_score[:,idx].sum(axis=-1)
    summary=[]
    for i,name in enumerate(NAMES):
        under=(score[i]*(err[i]<0)).sum(axis=-1).mean()
        over=(score[i]*(err[i]>0)).sum(axis=-1).mean()
        lo,hi=ci(boot[i])
        summary.append(dict(model=name,score_mean=float(mean_score[i]),score_sd=float(totals[i].std(ddof=1)),
            ci_low=lo,ci_high=hi,under_score_mean=float(under),over_score_mean=float(over),
            over_share=float(over/mean_score[i]),under_n_mean=float((err[i]<0).sum(axis=-1).mean()),
            over_n_mean=float((err[i]>0).sum(axis=-1).mean()),rmse_mean=float(rmse[i])))
    rr=rankdata(rmse,method="average");sr=rankdata(mean_score,method="average")
    for i,r in enumerate(summary):
        r["rmse_rank"]=float(rr[i]);r["score_rank"]=float(sr[i])
    write_csv(OUT/"resumo_score.csv",summary)
    pairs=[]
    for i,j in itertools.combinations(range(6),2):
        obs=float(mean_score[i]-mean_score[j])
        # Exchange whole vectors of five predictions for each engine under the paired null.
        diff=mean_engine_score[j]-mean_engine_score[i]
        extreme=0
        for start in range(0,B,500):
            n=min(500,B-start)
            mask=rng.integers(0,2,size=(n,100))
            delta=obs+2*(mask@diff)
            extreme+=int(np.sum(np.abs(delta)>=abs(obs)-1e-10))
        p=(extreme+1)/(B+1)
        lo,hi=ci(boot[i]-boot[j])
        pairs.append(dict(model_a=NAMES[i],model_b=NAMES[j],score_difference=obs,
                          ci_low=lo,ci_high=hi,permutation_p=p))
    for r,p in zip(pairs,holm([r["permutation_p"] for r in pairs])):r["holm_p"]=float(p)
    write_csv(OUT/"comparacoes_pareadas_score.csv",pairs)
    method=dict(metric="Média dos cinco scores NASA, cada score soma as penalidades dos 100 motores.",
        bootstrap="10.000 reamostragens pareadas por motor, preservando as cinco divisões e todas as técnicas. IC percentil de 95%, marginal.",
        permutation="10.000 permutações bilaterais, trocando o vetor completo de cinco contribuições de cada motor entre técnicas. Hipótese de permutabilidade pareada.",
        multiplicity="Holm para os 15 pares do Score NASA, família exploratória separada do RMSE.",
        seed=20261220,alpha=.05,
        caveat="Inferência condicional aos modelos ajustados e à independência entre motores. O teste oficial já foi consultado anteriormente.")
    (OUT/"metodologia.json").write_text(json.dumps(method,indent=2,ensure_ascii=False),encoding="utf-8")
    order=np.argsort(mean_score)
    fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
    ax.boxplot([totals[i] for i in order],tick_labels=[LABELS[i] for i in order],showmeans=True)
    ax.set_ylabel("Score NASA no teste");ax.set_title("Variação entre as cinco divisões")
    ax.tick_params(axis="x",rotation=25);ax.grid(axis="y",alpha=.25)
    fig.savefig(OUT/"boxplot_score.png",dpi=180);fig.savefig(OUT/"boxplot_score.pdf");plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
    under=(score*(err<0)).sum(axis=-1).mean(axis=1)
    over=(score*(err>0)).sum(axis=-1).mean(axis=1)
    x=np.arange(6)
    ax.bar(x,under,label="Subestimação",color="#2374ab")
    ax.bar(x,over,bottom=under,label="Superestimação",color="#c75a24")
    ax.set_xticks(x,LABELS,rotation=20);ax.set_ylabel("Contribuição média ao Score NASA")
    ax.legend();fig.savefig(OUT/"decomposicao_score.png",dpi=180);plt.close(fig)
    def fmt(v):return f"{v:.2f}".replace(".",",")
    lines=["# Comparação exploratória do Score NASA","","Menor score indica menor penalização.","",
           "| Técnica | Score médio | DP | Superestimação no score | Posição RMSE | Posição score |",
           "|---|---:|---:|---:|---:|---:|"]
    for i in order:
        r=summary[i]
        lines.append(f"| {LABELS[i]} | {fmt(r['score_mean'])} | {fmt(r['score_sd'])} | {fmt(100*r['over_share'])}% | {rr[i]:g} | {sr[i]:g} |")
    lines+=["","## Comparações pareadas","",
            "Valores de p ajustados por Holm, com nível de 5%.",""]
    for r in pairs:
        if r["holm_p"]<.05:
            lines.append(f"- {r['model_a']} × {r['model_b']}: diferença {fmt(r['score_difference'])}, p ajustado {r['holm_p']:.4g}.")
    lines+=["","Os intervalos e testes condicionam aos modelos ajustados. As cinco divisões compartilham o teste.",
            "Consulte comparacoes_pareadas_score.csv para todos os pares e intervalos."]
    (OUT/"leia_resultados.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines),flush=True)
if __name__=="__main__":main()
