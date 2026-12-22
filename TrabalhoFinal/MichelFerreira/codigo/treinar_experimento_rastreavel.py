"""Reproducible FD001 repeated holdout experiment."""
import os
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
os.environ.setdefault("MKL_NUM_THREADS","4")
import sys, json, platform, hashlib, time, copy
from pathlib import Path
from dataclasses import asdict
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb
import scipy
from cpe727.preprocessing import load_cycles, fit_standardizer, make_windows
from cpe727.models import CNNRegressor, LSTMRegressor, TransformerRegressor, AutoencoderRegressor
from cpe727.evaluation.metrics import regression_metrics

CODE = Path(__file__).resolve().parent
OUT = CODE / "resultados" / "experimento_rastreavel_v1"
OUT.mkdir(parents=True,exist_ok=True)
SEEDS=(42,43,44,45,46)
INIT=42
SENSORS=(2,3,4,7,8,9,11,12,13,14,15,17,20,21)
COLS=(1,2,3,4)+tuple(4+s for s in SENSORS)
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)

def dump(path,obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def save_npz(path,**values):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f: np.savez_compressed(f,**values)
    tmp.replace(path)

def save_torch(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)

def seed():
    np.random.seed(INIT)
    torch.manual_seed(INIT)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(INIT)

def batch(x,y,shuffle=False):
    ds=TensorDataset(torch.from_numpy(x),torch.from_numpy(y))
    return DataLoader(ds,batch_size=128,shuffle=shuffle,num_workers=0)

def fit(model,train,valid,folder,reconstruct=False,epochs=15,patience=None):
    folder.mkdir(parents=True,exist_ok=True)
    model.to(DEVICE)
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.001)
    best=float("inf"); best_epoch=-1; history=[]; seconds=0; stale=0; start_epoch=0
    last=folder/"last.pt"; best_file=folder/"best.pt"
    if last.exists():
        ck=torch.load(last,map_location=DEVICE,weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        best=ck["best"]; best_epoch=ck["best_epoch"]; history=ck["history"]
        seconds=ck["seconds"]; stale=ck["stale"]; start_epoch=len(history)
        torch.set_rng_state(ck["rng"].cpu())
        if DEVICE.type=="cuda" and ck["cuda_rng"] is not None: torch.cuda.set_rng_state_all(ck["cuda_rng"])
    for epoch in range(start_epoch,epochs):
        if patience is not None and stale>=patience: break
        start=perf_counter()
        scores=[]
        for data,training in ((train,True),(valid,False)):
            model.train(training); total=0.; count=0
            with torch.set_grad_enabled(training):
                for x,y in batch(*data,shuffle=training):
                    x=x.to(DEVICE); y=y.to(DEVICE)
                    if training: opt.zero_grad()
                    pred=model.reconstruct(x) if reconstruct else model(x)
                    loss=nn.functional.mse_loss(pred,x if reconstruct else y)
                    if training:
                        loss.backward(); opt.step()
                    total+=loss.item()*len(x); count+=len(x)
            scores.append(total/count)
        if DEVICE.type=="cuda": torch.cuda.synchronize()
        elapsed=perf_counter()-start; seconds+=elapsed
        history.append(dict(epoch=epoch+1,train_mse=scores[0],validation_mse=scores[1],seconds=elapsed))
        if scores[1]<best:
            best=scores[1]; best_epoch=epoch; stale=0
            save_torch(best_file,model.state_dict())
        else: stale+=1
        save_torch(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),best=best,
                             best_epoch=best_epoch,history=history,seconds=seconds,stale=stale,
                             rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all() if DEVICE.type=="cuda" else None))
        dump(folder/"history.json",history)
        print(folder.name,epoch+1,"/",epochs,"val",round(scores[1],5),flush=True)
    model.load_state_dict(torch.load(best_file,map_location=DEVICE,weights_only=True))
    model.eval()
    return dict(best_epoch=best_epoch+1,seconds=seconds,epochs=len(history))

def predict(model,x):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(x[i:i+128]).to(DEVICE)).cpu().numpy()
                               for i in range(0,len(x),128)])

def encode(model,x):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model.encode(torch.from_numpy(x[i:i+128]).to(DEVICE))
                          for i in range(0,len(x),128)])

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def metric(y,p):
    out=asdict(regression_metrics(y,p))
    e=np.asarray(p,dtype=np.float64)-y
    pen=np.expm1(np.where(e<0,-e/13,e/10))
    out.update(n=len(e),under_n=int((e<0).sum()),over_n=int((e>0).sum()),
               equal_n=int((e==0).sum()),under_score=float(pen[e<0].sum()),
               over_score=float(pen[e>0].sum()),score_per_sample=float(pen.mean()))
    return out,e,pen

def save_evaluation(folder,datasets,preds,info):
    folder.mkdir(parents=True,exist_ok=True)
    arrays={}; report={}
    for split,(_,y,ids,cycles) in datasets.items():
        p=np.asarray(preds[split]).reshape(-1)
        m,e,pen=metric(y,p)
        report[split]=m
        arrays.update({split+"_pred":p,split+"_error":e,split+"_score":pen,
                       split+"_true":y,split+"_engine":ids,split+"_cycle":cycles})
    save_npz(folder/"predictions.npz",**arrays)
    dump(folder/"metrics.json",dict(metrics=report,training=info))
    dump(folder/"complete.json",{"complete":True})

def cycles_for(rows,endpoint=False):
    units=np.unique(rows[:,0])
    return np.concatenate([np.array([np.max(rows[rows[:,0]==u,1])],dtype=np.int64)
                           if endpoint else np.sort(rows[rows[:,0]==u,1]).astype(np.int64)
                           for u in units])

def prepare(seed_split,rows,test_rows,test_rul,folder):
    units=np.unique(rows[:,0])
    valid_ids=np.random.default_rng(seed_split).choice(units,size=20,replace=False)
    mask=np.isin(rows[:,0],valid_ids)
    tr,va=rows[~mask],rows[mask]
    scaler=fit_standardizer(tr,columns=COLS)
    windows=[make_windows(tr,scaler,30,cap=125),make_windows(va,scaler,30,cap=125),
             make_windows(test_rows,scaler,30,targets=test_rul)]
    data={k:(w.windows,w.targets,w.engine_ids,cycles_for(raw,endpoint))
          for k,w,raw,endpoint in zip(("train","validation","test"),windows,
                                      (tr,va,test_rows),(False,False,True))}
    folder.mkdir(parents=True,exist_ok=True)
    save_npz(folder/"preprocessing.npz",mean=scaler.mean,std=scaler.std,columns=np.array(COLS),
             train_engines=np.unique(tr[:,0]).astype(int),validation_engines=np.unique(va[:,0]).astype(int),
             test_engines=np.unique(test_rows[:,0]).astype(int))
    return data

def complete(folder): return (folder/"complete.json").exists()

def run_split(s,rows,test_rows,test_rul):
    root=OUT/f"split_{s}"; root.mkdir(exist_ok=True)
    names=("xgboost","cnn","lstm","autoencoder_linear","autoencoder_mlp","transformer")
    if all(complete(root/n) for n in names):
        print("Complete split",s,flush=True); return
    data=prepare(s,rows,test_rows,test_rul,root)
    train=data["train"][:2]; valid=data["validation"][:2]; features=train[0].shape[2]
    for name in ("xgboost","cnn","lstm"):
        folder=root/name
        if complete(folder):continue
        seed()
        if name=="xgboost":
            folder.mkdir(exist_ok=True)
            model=xgb.XGBRegressor(objective="reg:squarederror",max_depth=6,n_estimators=500,
                                   learning_rate=.05,random_state=INIT,n_jobs=4,eval_metric="rmse")
            x,y=train; vx,vy=valid
            start=perf_counter()
            model.fit(x.reshape(len(x),-1),y,eval_set=[(x.reshape(len(x),-1),y),
                      (vx.reshape(len(vx),-1),vy)],verbose=False)
            seconds=perf_counter()-start
            model.save_model(folder/"model.json")
            dump(folder/"history.json",model.evals_result())
            preds={k:model.predict(v[0].reshape(len(v[0]),-1)) for k,v in data.items()}
            info=dict(seconds=seconds,minutes=seconds/60,best_iteration=500,
                      params=dict(max_depth=6,n_estimators=500,learning_rate=.05,seed=INIT))
        else:
            model=CNNRegressor(features) if name=="cnn" else LSTMRegressor(features)
            info=fit(model,train,valid,folder)
            info["minutes"]=info["seconds"]/60
            preds={k:predict(model,v[0]) for k,v in data.items()}
        save_evaluation(folder,data,preds,info)
        print("Saved",s,name,flush=True)
    if not all(complete(root/n) for n in ("autoencoder_linear","autoencoder_mlp")):
        seed()
        ae=AutoencoderRegressor(30,features)
        pre=fit(ae,train,valid,root/"autoencoder_pretraining",reconstruct=True)
        z={k:encode(ae,v[0]) for k,v in data.items()}
        if not complete(root/"autoencoder_linear"):
            folder=root/"autoencoder_linear"; folder.mkdir(exist_ok=True)
            start=perf_counter()
            ztr=z["train"].cpu().numpy().astype(np.float64)
            design=np.column_stack((ztr,np.ones(len(ztr))))
            beta=np.linalg.lstsq(design,train[1].astype(np.float64),rcond=None)[0]
            linear=copy.deepcopy(ae)
            with torch.no_grad():
                linear.regressor.weight.copy_(torch.as_tensor(beta[:-1],device=DEVICE).reshape(1,-1))
                linear.regressor.bias.copy_(torch.as_tensor(beta[-1:],device=DEVICE))
            seconds=pre["seconds"]+perf_counter()-start
            save_torch(folder/"model.pt",linear.state_dict())
            dump(folder/"linear_head.json",{"coefficients":beta.tolist(),"method":"least_squares","pretraining":pre})
            save_evaluation(folder,data,{k:predict(linear,v[0]) for k,v in data.items()},
                            dict(seconds=seconds,minutes=seconds/60,pretraining=pre))
        if not complete(root/"autoencoder_mlp"):
            seed()
            head=Head()
            ytr=train[1]; mu=float(ytr.mean()); sd=float(ytr.std())
            ht=(z["train"].cpu().numpy(),((ytr-mu)/sd).astype(np.float32))
            hv=(z["validation"].cpu().numpy(),((valid[1]-mu)/sd).astype(np.float32))
            folder=root/"autoencoder_mlp"
            info=fit(head,ht,hv,folder/"head",epochs=50,patience=10)
            ae.regressor=nn.Sequential(copy.deepcopy(head.net[0]),nn.ReLU(),copy.deepcopy(head.net[2])).to(DEVICE)
            with torch.no_grad():
                ae.regressor[-1].weight.mul_(sd)
                ae.regressor[-1].bias.mul_(sd).add_(mu)
            # Autoencoder forward expects a singleton last dimension.
            seconds=pre["seconds"]+info["seconds"]
            save_torch(folder/"model.pt",ae.state_dict())
            info.update(seconds=seconds,minutes=seconds/60,pretraining=pre,target_mean=mu,target_std=sd,
                        head_loss_scale="standardized RUL")
            save_evaluation(folder,data,{k:predict(ae,v[0]) for k,v in data.items()},info)
        print("Saved",s,"autoencoders",flush=True)
    folder=root/"transformer"
    if not complete(folder):
        seed()
        model=TransformerRegressor(features,30,64,4,2)
        info=fit(model,train,valid,folder)
        info["minutes"]=info["seconds"]/60
        save_evaluation(folder,data,{k:predict(model,v[0]) for k,v in data.items()},info)
        print("Saved",s,"transformer",flush=True)

def main():
    files=[CODE/"dados"/n for n in ("train_FD001.txt","test_FD001.txt","RUL_FD001.txt")]
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    meta=dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),
              torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,xgboost=xgb.__version__,
              device=str(DEVICE),threads=torch.get_num_threads(),seeds=list(SEEDS),
              initialization_seed=INIT,window=30,training_rul_cap=125,columns=list(COLS),
              data_sha256=hashes,protocol="80/20 por motor; teste oficial fixo; sem reajuste nos 100",
              neural_epochs=15,mlp_head_epochs=50,mlp_patience=10,
              timing="treino e validação; exclui I/O e inferência; autoencoder inclui pré-treino")
    if (OUT/"environment.json").exists():
        prior=json.loads((OUT/"environment.json").read_text(encoding="utf-8"))
        if prior["data_sha256"]!=hashes: raise ValueError("Dados mudaram; use outra pasta de experimento.")
    else: dump(OUT/"environment.json",meta)
    rows=load_cycles(files[0]); test_rows=load_cycles(files[1])
    rul=np.loadtxt(files[2],dtype=np.float32,ndmin=1)
    for s in SEEDS:
        print("Starting split",s,flush=True)
        run_split(s,rows,test_rows,rul)
    print("Training complete",flush=True)

if __name__=="__main__":main()
