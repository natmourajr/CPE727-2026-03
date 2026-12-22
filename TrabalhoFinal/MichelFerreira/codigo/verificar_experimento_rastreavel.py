"""Audit saved metrics and reproduce official-test predictions from checkpoints."""
import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from torch import nn
import xgboost as xgb
from cpe727.preprocessing import load_cycles, make_windows
from cpe727.preprocessing.entities import Standardizer
from cpe727.models import CNNRegressor,LSTMRegressor,TransformerRegressor,AutoencoderRegressor
from cpe727.evaluation.metrics import regression_metrics

ROOT=Path(__file__).resolve().parent
EXP=ROOT/"resultados"/"experimento_rastreavel_v1"
NAMES=("xgboost","cnn","lstm","autoencoder_linear","autoencoder_mlp","transformer")
torch.set_num_threads(4)
def main():
    rows=load_cycles(ROOT/"dados"/"test_FD001.txt")
    rul=np.loadtxt(ROOT/"dados"/"RUL_FD001.txt",dtype=np.float32,ndmin=1)
    checks=[]
    for seed in range(42,47):
        root=EXP/f"split_{seed}"
        with np.load(root/"preprocessing.npz") as p:
            assert not np.intersect1d(p["train_engines"],p["validation_engines"]).size
            scaler=Standardizer(p["mean"],p["std"],tuple(map(int,p["columns"])))
        test=make_windows(rows,scaler,30,targets=rul)
        for name in NAMES:
            folder=root/name
            with np.load(folder/"predictions.npz") as p:
                assert np.array_equal(test.engine_ids,p["test_engine"])
                assert np.allclose(test.targets,p["test_true"])
                expected=p["test_pred"].copy()
                report=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
                for split in ("train","validation","test"):
                    m=asdict(regression_metrics(p[split+"_true"],p[split+"_pred"]))
                    for key,value in m.items():
                        assert np.isclose(value,report["metrics"][split][key],rtol=1e-7,atol=1e-7),(seed,name,split,key)
            if name=="xgboost":
                model=xgb.XGBRegressor(n_jobs=4)
                model.load_model(folder/"model.json")
                actual=model.predict(test.windows.reshape(len(test.windows),-1))
            else:
                if name=="cnn":model=CNNRegressor(test.windows.shape[2])
                elif name=="lstm":model=LSTMRegressor(test.windows.shape[2])
                elif name=="transformer":model=TransformerRegressor(test.windows.shape[2],30,64,4,2)
                else:
                    model=AutoencoderRegressor(30,test.windows.shape[2])
                    if name=="autoencoder_mlp":
                        model.regressor=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,1))
                checkpoint=folder/("model.pt" if name.startswith("autoencoder") else "best.pt")
                model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
                model.eval()
                with torch.inference_mode():
                    actual=np.concatenate([model(torch.from_numpy(test.windows[i:i+128])).numpy()
                                           for i in range(0,len(test.windows),128)])
            maxdiff=float(np.max(np.abs(actual-expected)))
            assert np.allclose(actual,expected,rtol=1e-4,atol=1e-3),(seed,name,maxdiff)
            checks.append(dict(seed=seed,model=name,max_prediction_difference=maxdiff))
    (EXP/"analise"/"verificacao_checkpoints.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(f"Verificados {len(checks)} modelos e todas as métricas.",flush=True)
if __name__=="__main__":main()
