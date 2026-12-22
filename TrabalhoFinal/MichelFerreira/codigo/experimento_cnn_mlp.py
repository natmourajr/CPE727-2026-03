"""CNN com cabeça MLP, comparada à CNN original nas mesmas cinco divisões."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="4"
import csv, json, hashlib, platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import treinar_experimento_rastreavel as ref
from cpe727.models import CNNRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=ref.CODE/"resultados"/"cnn_mlp_v1"
BASE=ref.OUT
class CNNMLP(CNNRegressor):
    def __init__(self,features):
        super().__init__(features)
        self.output=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

def read(path): return json.loads(path.read_text(encoding="utf-8"))
def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def evaluate():
    records=[]; errors={}; histories={}
    for name in ("cnn","cnn_mlp"):
        errors[name]=[]; histories[name]=[]
        for seed in ref.SEEDS:
            folder=(BASE/f"split_{seed}"/"cnn" if name=="cnn"
                    else ROOT/f"split_{seed}"/"cnn_mlp")
            report=read(folder/"metrics.json")
            for split,m in report["metrics"].items():
                records.append(dict(model=name,seed=seed,split=split,**m,
                                    training_seconds=report["training"]["seconds"],
                                    training_minutes=report["training"]["seconds"]/60))
            histories[name].append(read(folder/"history.json"))
            with np.load(folder/"predictions.npz") as z:
                order=np.argsort(z["test_engine"])
                ids=z["test_engine"][order]; y=z["test_true"][order]
                if name=="cnn" and len(errors[name])==0: base_ids,base_y=ids.copy(),y.copy()
                assert np.array_equal(ids,base_ids) and np.array_equal(y,base_y)
                errors[name].append(z["test_error"][order])
    write_csv(ROOT/"metricas_por_divisao.csv",records)
    summary=[]
    for name in ("cnn","cnn_mlp"):
        for split in ("train","validation","test"):
            subset=[r for r in records if r["model"]==name and r["split"]==split]
            row=dict(model=name,split=split,n_splits=len(subset))
            for key in ("rmse","mae","score","under_score","over_score","training_seconds","training_minutes"):
                a=np.array([r[key] for r in subset])
                row[key+"_mean"]=float(a.mean());row[key+"_sd"]=float(a.std(ddof=1))
            summary.append(row)
    write_csv(ROOT/"resumo_metricas.csv",summary)
    rng=np.random.default_rng(20261219)
    a=np.array(errors["cnn"],dtype=float); b=np.array(errors["cnn_mlp"],dtype=float)
    def metrics(e):
        return np.stack([np.sqrt((e**2).mean(axis=-1)),np.abs(e).mean(axis=-1),
                         np.expm1(np.where(e<0,-e/13,e/10)).sum(axis=-1)],axis=-1)
    observed=(metrics(b)-metrics(a)).mean(axis=0)
    boot=[]
    for _ in range(50):
        idx=rng.integers(0,100,size=(200,100))
        boot.append((metrics(b[:,idx])-metrics(a[:,idx])).mean(axis=0))
    boot=np.concatenate(boot)
    comparisons=[]
    for j,name in enumerate(("rmse","mae","score")):
        lo,hi=np.percentile(boot[:,j],[2.5,97.5])
        comparisons.append(dict(metric=name,difference_cnn_mlp_minus_cnn=float(observed[j]),
                                ci_low=float(lo),ci_high=float(hi)))
    write_csv(ROOT/"comparacao_pareada.csv",comparisons)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
    for ax,name,label in zip(axes,("cnn","cnn_mlp"),("CNN linear","CNN + MLP")):
        for seed,h in zip(ref.SEEDS,histories[name]):
            x=[v["epoch"] for v in h]
            line=ax.plot(x,[v["train_mse"] for v in h],label=str(seed))[0]
            ax.plot(x,[v["validation_mse"] for v in h],"--",color=line.get_color())
        ax.set(title=label,xlabel="Época",ylabel="MSE");ax.grid(alpha=.2)
        ax.set_yscale("log");ax.legend(title="Divisão")
    fig.suptitle("Treino (contínuo) e validação (tracejado)")
    fig.savefig(ROOT/"curvas_cnn_mlp.png",dpi=180);plt.close(fig)
    print(json.dumps(dict(test=[r for r in summary if r["split"]=="test"],
                          paired=comparisons),ensure_ascii=False,indent=2),flush=True)

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    files=[ref.CODE/"dados"/n for n in ("train_FD001.txt","test_FD001.txt","RUL_FD001.txt")]
    meta=dict(seeds=list(ref.SEEDS),initialization=ref.INIT,device=str(ref.DEVICE),
              threads=torch.get_num_threads(),torch=torch.__version__,numpy=np.__version__,
              platform=platform.platform(),columns=list(ref.COLS),
              data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              architecture="CNN original + Linear(64,32), ReLU, Linear(32,1)",
              training="Adam .001, batch 128, 15 epochs, best validation MSE; timing as baseline",
              bootstrap="10000 paired engine resamples, preserving five splits; conditional 95% percentile CI")
    mp=ROOT/"environment.json"
    if mp.exists(): assert read(mp)["data_sha256"]==meta["data_sha256"]
    else: ref.dump(mp,meta)
    rows=ref.load_cycles(files[0]); test=ref.load_cycles(files[1])
    rul=np.loadtxt(files[2],dtype=np.float32,ndmin=1)
    for seed in ref.SEEDS:
        root=ROOT/f"split_{seed}";root.mkdir(exist_ok=True)
        folder=root/"cnn_mlp"
        if ref.complete(folder):continue
        data=ref.prepare(seed,rows,test,rul,root)
        with np.load(BASE/f"split_{seed}"/"preprocessing.npz") as old, np.load(root/"preprocessing.npz") as new:
            for key in old.files: assert np.array_equal(old[key],new[key]),key
        with np.load(BASE/f"split_{seed}"/"cnn"/"predictions.npz") as old:
            for split,(_,y,ids,cycles) in data.items():
                assert np.array_equal(old[split+"_true"],y)
                assert np.array_equal(old[split+"_engine"],ids)
                assert np.array_equal(old[split+"_cycle"],cycles)
        ref.seed()
        model=CNNMLP(data["train"][0].shape[-1])
        info=ref.fit(model,data["train"][:2],data["validation"][:2],folder)
        info.update(minutes=info["seconds"]/60,head="64-32-1 ReLU")
        ref.save_evaluation(folder,data,{k:ref.predict(model,v[0]) for k,v in data.items()},info)
        print("Saved",seed,flush=True)
    evaluate()
if __name__=="__main__":main()
