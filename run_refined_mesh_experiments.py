"""Recompute inversion methods on the mesh selected by response convergence."""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("MPLBACKEND","Agg")
import argparse
import json
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.stats import qmc
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
import mesh_resolution_study as ms
import groundwater_workflow as gw
import deep_learning_experiments as inv
import forward_surrogate_experiments as fwd
import active_forward_refinement as active

torch.set_num_threads(1)
SEEDS=(11,23,37)
WORKERS=int(os.environ.get("MESH_OGS_WORKERS","8"))
MAX_OGS_BUDGET=512


def progress(stage,**fields):
    value={"stage":stage,"time":time.strftime("%Y-%m-%d %H:%M:%S"),**fields}
    ms.write_json(gw.RESULTS_DIR/"progress.json",value)
    print(json.dumps(value),flush=True)


def initialize():
    selection=json.loads((ms.STUDY/"selection.json").read_text(encoding="utf-8"))
    level=selection["selected_level"]
    ms.configure(level)
    gw.normalized_misfit=ms.misfit
    return level


def database():
    targets=pd.read_csv(ms.ROOT/"results"/"material_test_points.csv")[["x","y","z"]].to_numpy()
    truth=ms.run_saved(gw.TRUE_PARAMETER_VECTOR,"truth",targets,keep_raw=True)
    observation_path=gw.RESULTS_DIR/"observations.npz"
    if not observation_path.exists():
        rng=np.random.default_rng(20260912)
        pressure=truth["pressure"].copy(); velocity=truth["velocity"].copy()
        pressure[:,1:]*=1+0.002*rng.standard_normal(pressure[:,1:].shape)
        velocity[:,1:]*=np.exp(0.002*rng.standard_normal(velocity[:,1:].shape))
        np.savez_compressed(observation_path,pressure=pressure,velocity=velocity,times=truth["times"],targets=targets,
                            true_parameters=gw.TRUE_PARAMETER_VECTOR,source="fixed-coordinate OGS truth plus seeded multiplicative 0.2 percent noise")
    parameters=qmc.scale(qmc.Sobol(14,scramble=True,seed=20260912).random_base2(8),ms.LOWER,ms.UPPER)
    external=qmc.scale(qmc.Sobol(14,scramble=True,seed=20260913).random_base2(5),ms.LOWER,ms.UPPER)
    for role,array in [("train",parameters),("external",external)]:
        jobs=list(enumerate(array))
        def run(job):
            i,p=job
            r=ms.run_saved(p,f"{role}_{i:04d}",targets)
            return {"role":role,"index":i,"seconds":float(r["elapsed_seconds"]),"file":f"{role}_{i:04d}.npz"}
        rows=[]
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for row in pool.map(run,jobs):
                rows.append(row)
                if len(rows)%16==0: progress("database",role=role,completed=len(rows),total=len(array))
        pd.DataFrame(rows).to_csv(gw.RESULTS_DIR/f"{role}_manifest.csv",index=False)
    data=load_data()
    np.savez_compressed(gw.RESULTS_DIR/"training_dataset.npz",parameters=data["parameters"],responses=data["responses"],mesh_level=initialize())
    progress("database_complete",training=256,external=32)


def load_data():
    obs=dict(np.load(gw.RESULTS_DIR/"observations.npz"))
    out={"obs":obs,"shape":obs["pressure"].shape}
    for role,count in [("train",256),("external",32)]:
        records=[dict(np.load(gw.DATASET_DIR/f"{role}_{i:04d}.npz")) for i in range(count)]
        parameters=np.array([r["parameters"] for r in records])
        responses=np.array([gw.result_feature_vector(r) for r in records])
        features=np.array([inv._observation_feature(r)[0] for r in records])
        prefix="" if role=="train" else "external_"
        out[prefix+"parameters"]=parameters; out[prefix+"responses"]=responses;out[prefix+"features"]=features
    return out


def forward_physical_error(predicted, actual, shape):
    """One fixed normalization for all sample sizes, excluding initial conditions."""
    n=int(np.prod(shape))
    dp=(np.asarray(predicted)[:,:n]-np.asarray(actual)[:,:n]).reshape(-1,*shape)[:,:,1:]/1e7
    dq=(np.asarray(predicted)[:,n:]-np.asarray(actual)[:,n:]).reshape(-1,*shape)[:,:,1:]
    return float(np.sqrt((np.mean(dp**2)+np.mean(dq**2))/2))


def model_run(data,direction,architecture,count,seed,config=None,epochs=700,tag="baseline",hpo=False):
    model_dir=gw.RESULTS_DIR/"models"; model_dir.mkdir(exist_ok=True)
    key=f"{direction}_{architecture}_n{count}_s{seed}_{tag}"
    metric_path=model_dir/f"{key}.json"
    if metric_path.exists(): return json.loads(metric_path.read_text(encoding="utf-8"))
    started=time.perf_counter()
    X=data["parameters"][:count]; Y=data["responses"][:count]
    tr,va=fwd._split(count,seed)
    if direction=="forward":
        if architecture=="Ridge":
            xs=StandardScaler().fit(X[tr]); ys=StandardScaler().fit(Y[tr])
            model=Ridge(alpha=1.).fit(xs.transform(X[tr]),ys.transform(Y[tr]))
            vp=ys.inverse_transform(model.predict(xs.transform(X[va])))
            teX=X[va] if hpo else data["external_parameters"]; teY=Y[va] if hpo else data["external_responses"]
            ep=ys.inverse_transform(model.predict(xs.transform(teX)))
            metric={"validation_nrmse":float(np.sqrt(np.mean(((vp-Y[va])/ys.scale_)**2))),
                    "external_nrmse":float(np.sqrt(np.mean(((ep-teY)/ys.scale_)**2))),"training_seconds":time.perf_counter()-started}
            metric["external_physical_nrmse"]=forward_physical_error(ep,teY,data["shape"])
            run={"model":model,"x_scaler":xs,"y_scaler":ys,"config":None}
            joblib.dump(run,model_dir/f"{key}.joblib")
        else:
            cfg=fwd.ForwardConfig(architecture=architecture,**(config or {}))
            run=fwd._fit(X,Y,X[va] if hpo else data["external_parameters"],Y[va] if hpo else data["external_responses"],data["shape"],cfg,seed,epochs,120)
            metric={k:run[k] for k in ("validation_nrmse","external_nrmse","training_seconds","best_epoch")}
            metric["external_physical_nrmse"]=forward_physical_error(run["external_prediction"],Y[va] if hpo else data["external_responses"],data["shape"])
            torch.save({"state":run["model"].state_dict(),"config":asdict(cfg),"shape":data["shape"]},model_dir/f"{key}.pt")
            joblib.dump((run["x_scaler"],run["y_scaler"]),model_dir/f"{key}_scalers.joblib")
            pd.DataFrame(run["history"]).to_csv(model_dir/f"{key}_history.csv",index=False)
    else:
        features=data["features"][:count];labels=X
        teX=features[va] if hpo else data["external_features"]; teY=labels[va] if hpo else data["external_parameters"]
        if architecture=="Ridge":
            xs=StandardScaler().fit(features[tr]);ys=StandardScaler().fit(labels[tr])
            model=Ridge(alpha=1.).fit(xs.transform(features[tr]),ys.transform(labels[tr]))
            vp=ys.inverse_transform(model.predict(xs.transform(features[va])))
            ep=ys.inverse_transform(model.predict(xs.transform(teX)))
            prediction=np.clip(ys.inverse_transform(model.predict(xs.transform(inv._observation_feature(data["obs"]))))[0],ms.LOWER,ms.UPPER)
            metric={"validation_nrmse":float(np.sqrt(np.mean(((vp-labels[va])/(ms.UPPER-ms.LOWER))**2))),
                    "external_nrmse":float(np.sqrt(np.mean(((ep-teY)/(ms.UPPER-ms.LOWER))**2))),"training_seconds":time.perf_counter()-started}
            joblib.dump({"model":model,"x_scaler":xs,"y_scaler":ys},model_dir/f"{key}.joblib")
        else:
            cfg=inv.NetworkConfig(architecture=architecture,**(config or {}))
            fit=inv._fit_conditional_gan if architecture=="cGAN" else inv._fit_network
            run=fit(features[tr],labels[tr],features[va],labels[va],teX,teY,data["shape"],cfg,seed,epochs,120)
            metric={"validation_nrmse":run["validation_rmse"],"external_nrmse":run["test_rmse"],
                    "training_seconds":run["training_seconds"],"best_epoch":run["best_epoch"]}
            prediction=inv._predict_observation(run,data["obs"])
            torch.save({"state":run["model"].state_dict(),"config":asdict(cfg)},model_dir/f"{key}.pt")
            joblib.dump((run["x_scaler"],run["y_scaler"]),model_dir/f"{key}_scalers.joblib")
            pd.DataFrame(run["history"]).to_csv(model_dir/f"{key}_history.csv",index=False)
        metric["observation_parameters"]=prediction.tolist()
    metric.update(key=key,direction=direction,architecture=architecture,sample_count=count,seed=seed,tag=tag,config=config or {},hpo=hpo)
    ms.write_json(metric_path,metric)
    progress("learning",model=key,validation=metric["validation_nrmse"],external=metric["external_nrmse"])
    return metric


def restore_forward(metric):
    folder=gw.RESULTS_DIR/"models";key=metric["key"]
    if metric["architecture"]=="Ridge": return joblib.load(folder/f"{key}.joblib")
    saved=torch.load(folder/f"{key}.pt",weights_only=False)
    cfg=fwd.ForwardConfig(**saved["config"])
    model=fwd._build_network(cfg,14,*saved["shape"]);model.load_state_dict(saved["state"]);model.eval()
    xs,ys=joblib.load(folder/f"{key}_scalers.joblib")
    return {"model":model,"x_scaler":xs,"y_scaler":ys,"config":cfg}


def predict_forward(run,p):
    if isinstance(run["model"],Ridge):
        return run["y_scaler"].inverse_transform(run["model"].predict(run["x_scaler"].transform(np.asarray(p).reshape(1,-1))))[0]
    return fwd._predict(run,p)


def learning():
    data=load_data();rows=[];hp=[];selected={}
    for direction in ("inverse","forward"):
        for count in (16,32,64,128,256):
            for seed in SEEDS:
                for arch in ("Ridge","MLP"):
                    rows.append(model_run(data,direction,arch,count,seed))
        for arch in (("CNN1D","GRU","Transformer","cGAN") if direction=="inverse" else ("CNN1D","GRU","Transformer")):
            for seed in SEEDS:rows.append(model_run(data,direction,arch,256,seed))
        rng=np.random.default_rng(20260915)
        configs=[{"width":int(rng.choice([64,96,128])),"depth":int(rng.choice([2,3])),
                  "dropout":float(rng.choice([0.,0.05,0.1])),"learning_rate":float(10**rng.uniform(-3.3,-2.5)),
                  "weight_decay":float(10**rng.uniform(-6,-3)),"activation":str(rng.choice(["GELU","SiLU"]))} for _ in range(9)]
        survivors=list(range(9))
        for epochs in (80,240,700):
            stage=[]
            for i in survivors:
                m=model_run(data,direction,"MLP",256,11,configs[i],epochs,tag=f"hpo{i}_e{epochs}",hpo=True)
                hp.append(m);stage.append((m["validation_nrmse"],i))
            survivors=[i for _,i in sorted(stage)[:max(1,len(stage)//3)]]
        best_config=configs[survivors[0]]
        for seed in SEEDS: rows.append(model_run(data,direction,"MLP",256,seed,best_config,700,tag="tuned"))
        frame=pd.DataFrame([r for r in rows if r["direction"]==direction and r["sample_count"]==256 and r["architecture"]!="Ridge"])
        # Choice is locked by validation; target-observation OGS outcomes do not select the model.
        group=frame.groupby(["architecture","tag"])["validation_nrmse"].mean().idxmin()
        candidates=frame[(frame.architecture==group[0])&(frame.tag==group[1])]
        selected[direction]=candidates.loc[candidates.validation_nrmse.idxmin()].to_dict()
    pd.DataFrame(rows).to_csv(gw.RESULTS_DIR/"learning_results.csv",index=False)
    pd.DataFrame(hp).to_csv(gw.RESULTS_DIR/"hpo_results.csv",index=False)
    ms.write_json(gw.RESULTS_DIR/"selected_models.json",selected)
    progress("learning_complete",models=len(rows),hpo_models=len(hp))


def objective_response(response,obs):
    n=obs["pressure"].size
    return ms.misfit(response[:n].reshape(obs["pressure"].shape),10**np.clip(response[n:].reshape(obs["pressure"].shape),-30,10),obs)


def surrogate_search(run,obs,seed):
    values=[];history=[];started=time.perf_counter()
    def fun(p):
        v=objective_response(predict_forward(run,p),obs);values.append(v);return v
    def callback(xk,convergence):
        history.append({"generation":len(history)+1,"evaluations":len(values),"surrogate_best":float(min(values))})
    result=differential_evolution(fun,gw.PARAMETER_BOUNDS,strategy="best1bin",maxiter=150,popsize=5,
                                  seed=seed,polish=False,callback=callback,tol=1e-8)
    return result.x,float(result.fun),history,time.perf_counter()-started


def learned_inversion(rounds=8):
    obs=load_data()["obs"]
    selected=json.loads((gw.RESULTS_DIR/"selected_models.json").read_text(encoding="utf-8"))
    p=np.array(selected["inverse"]["observation_parameters"])
    r=ms.run_saved(p,"inverse_selected",obs["targets"])
    ms.write_json(gw.RESULTS_DIR/"inverse_result.json",{"parameters":p.tolist(),"objective":ms.misfit(r["pressure"],r["velocity"],obs),"ogs_budget":257,"selected_model":selected["inverse"]["key"]})
    run=restore_forward(selected["forward"])
    p,js,history,search_seconds=surrogate_search(run,obs,20260917)
    pd.DataFrame(history).to_csv(gw.RESULTS_DIR/"global_surrogate_history.csv",index=False)
    r=ms.run_saved(p,"active_initial",obs["targets"])
    center=p.copy();response=gw.result_feature_vector(r);best=ms.misfit(r["pressure"],r["velocity"],obs)
    initial=best;trace=[{"round":0,"ogs_budget":257,"objective":best,"surrogate_objective":js,"proposal_ogs":best}]
    manifest=[{"label":"active_initial","seconds":float(r["elapsed_seconds"]),"objective":best}]
    radius=.1
    # The physical stopping rule also applies to the global initial candidate.
    # Save round zero even when no local refinement is needed.
    pd.DataFrame(trace).to_csv(gw.RESULTS_DIR/"active_history.csv",index=False)
    pd.DataFrame(manifest).to_csv(gw.RESULTS_DIR/"active_manifest.csv",index=False)
    effective_rounds=0 if best<=1e-4 else rounds
    for round_id in range(1,effective_rounds+1):
        params=active._local_axis_design(center,radius)
        def calculate(job):
            i,q=job;label=f"active_r{round_id:02d}_axis{i:02d}"
            s=ms.run_saved(q,label,obs["targets"])
            return q,gw.result_feature_vector(s),ms.misfit(s["pressure"],s["velocity"],obs),float(s["elapsed_seconds"]),label
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:computed=list(pool.map(calculate,enumerate(params)))
        lp=np.vstack([center,params]);lr=np.vstack([response]+[c[1] for c in computed])
        local=active._fit_local_forward(lp,lr)
        proposal,jpred,lh=active._optimize_local(local,center,radius,obs,round_id)
        pd.DataFrame(lh).to_csv(gw.RESULTS_DIR/f"local_surrogate_history_r{round_id:02d}.csv",index=False)
        s=ms.run_saved(proposal,f"active_r{round_id:02d}_proposal",obs["targets"])
        jp=ms.misfit(s["pressure"],s["velocity"],obs)
        candidates=[(best,center,response)]+[(c[2],c[0],c[1]) for c in computed]+[(jp,proposal,gw.result_feature_vector(s))]
        jb,pb,rb=min(candidates,key=lambda x:x[0]);improved=jb<best
        if improved:center=pb.copy();response=rb.copy();best=float(jb)
        radius=max(.004,radius*(.72 if improved else .5))
        manifest.extend({"label":c[4],"seconds":c[3],"objective":c[2]} for c in computed)
        manifest.append({"label":f"active_r{round_id:02d}_proposal","seconds":float(s["elapsed_seconds"]),"objective":jp})
        trace.append({"round":round_id,"ogs_budget":256+len(manifest),"objective":best,"surrogate_objective":jpred,"proposal_ogs":jp})
        pd.DataFrame(trace).to_csv(gw.RESULTS_DIR/"active_history.csv",index=False)
        pd.DataFrame(manifest).to_csv(gw.RESULTS_DIR/"active_manifest.csv",index=False)
        progress("active_refinement",round=round_id,ogs_budget=256+len(manifest),objective=best)
        if best<=1e-4:break
    # Final response already exists in a completed design/proposal run.
    np.savez_compressed(gw.RESULTS_DIR/"active_result.npz",parameters=center,response=response)
    ms.write_json(gw.RESULTS_DIR/"active_result.json",{"parameters":center.tolist(),"objective":best,"initial_objective":initial,
                   "ogs_budget":256+len(manifest),"rounds":len(trace)-1,"selected_model":selected["forward"]["key"],
                   "global_search_seconds":search_seconds,"target":1e-4,"target_reached":best<=1e-4})
    timings=[]
    for _ in range(300):
        start=time.perf_counter();objective_response(predict_forward(run,center),obs);timings.append(time.perf_counter()-start)
    ms.write_json(gw.RESULTS_DIR/"prediction_timing.json",{"median_seconds":float(np.median(timings)),"repeats":len(timings)})


def direct(budget=MAX_OGS_BUDGET):
    """Enforce an actual solver-call budget even inside a partial DE generation."""
    path=gw.RESULTS_DIR/"direct_result.json"
    if path.exists() and json.loads(path.read_text())["ogs_budget"]>=budget:return
    obs=dict(np.load(gw.RESULTS_DIR/"observations.npz"));lock=threading.Lock();records=[];history=[];cache={};counter=0
    def objective(p):
        nonlocal counter
        key=tuple(np.round(p,12))
        with lock:
            if key in cache:return cache[key]
            if counter>=budget:return 1e12
            counter+=1;index=counter
        r=ms.run_saved(p,f"direct_{index:05d}",obs["targets"])
        value=ms.misfit(r["pressure"],r["velocity"],obs)
        with lock:
            record={"launch_index":index,"completion_index":len(records)+1,"launched_at_completion":counter,
                    "objective":value,"seconds":float(r["elapsed_seconds"]),**gw.parameter_record(p)}
            records.append(record);cache[key]=value
            pd.DataFrame(records).to_csv(gw.RESULTS_DIR/"direct_trace.csv",index=False,encoding="utf-8-sig")
        return value
    def callback(xk,convergence):
        history.append({"generation":len(history)+1,"ogs_calls":len(records),"objective":min(r["objective"] for r in records)})
        progress("direct_de",completed=len(records),budget=budget,best=history[-1]["objective"])
        return counter>=budget
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        differential_evolution(objective,gw.PARAMETER_BOUNDS,maxiter=1000,popsize=2,seed=20260918,
                              strategy="best1bin",polish=False,workers=pool.map,updating="deferred",tol=0,atol=0,callback=callback)
    best=min(records,key=lambda r:r["objective"])
    pd.DataFrame(history).to_csv(gw.RESULTS_DIR/"direct_generation_history.csv",index=False)
    ms.write_json(path,{"parameters":[best[n] for n in gw.PARAMETER_NAMES],"objective":best["objective"],
                       "ogs_budget":len(records),"budget_limit":budget,"best_launch_index":best["launch_index"],
                       "generations":len(history),"wall_seconds":time.perf_counter()-start,
                       "stopping_rule":"completed real OGS budget, including partial final generation"})
    progress("direct_complete",ogs_calls=len(records),objective=best["objective"])


def main():
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["database","learning","learned","direct","all"]);parser.add_argument("--budget",type=int,default=512);args=parser.parse_args()
    level=initialize();progress("start",level=level,command=args.stage)
    if args.stage in ("database","all"):database()
    if args.stage in ("learning","all"):learning()
    if args.stage in ("learned","all"):learned_inversion()
    if args.stage in ("direct","all"):direct(args.budget)


if __name__=="__main__":main()
