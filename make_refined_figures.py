"""English, vector scientific figures from the selected-mesh OGS records."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import mesh_resolution_study as ms
import groundwater_workflow as gw

COLORS=["#245C89","#D17928","#35826B","#8061A0","#AA4B55","#6D777E"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.labelsize":12,
                     "axes.titlesize":13,"legend.fontsize":11,"axes.spines.top":False,
                     "axes.spines.right":False,"svg.fonttype":"path","pdf.fonttype":42,
                     "savefig.dpi":320,"axes.prop_cycle":plt.cycler(color=COLORS)})


def setup():
    level=json.loads((ms.STUDY/"selection.json").read_text(encoding="utf-8"))["selected_level"]
    ms.configure(level)


def save(fig,name):
    for ext in ("png","pdf","svg"):
        fig.savefig(gw.FIGURES_DIR/f"{name}.{ext}",bbox_inches="tight",facecolor="white")
    plt.close(fig)


def read(name):
    return json.loads((gw.RESULTS_DIR/name).read_text(encoding="utf-8"))


def mesh_figures():
    frame=pd.read_csv(ms.STUDY/"mesh_screen.csv")
    fig,axs=plt.subplots(1,3,figsize=(10.3,3.1),layout="constrained")
    for sid,style in zip(range(3),["o-","s--","^:"]):
        a=frame[frame.scenario==sid]
        label=["Reference","Higher k and φ","Lower k and φ"][sid]
        axs[0].plot(a.level[:2],100*a.pressure_fullscale_rmse[:2],style,label=label)
        axs[1].plot(a.level[:2],a.log_velocity_rmse[:2],style)
    axs[0].axhline(2,color="0.5",ls=":",lw=.8)
    axs[1].axhline(.1,color="0.5",ls=":",lw=.8)
    axs[0].set(ylabel="Pressure RMSE / boundary contrast (%)",title="(a) Pressure sensitivity",xticks=[1,2],xticklabels=["9,568","76,544"],xlabel="Number of elements")
    axs[1].set(ylabel="RMSE of log10 Darcy speed",title="(b) Velocity sensitivity",xticks=[1,2],xticklabels=["9,568","76,544"],xlabel="Number of elements",yscale="log")
    a=frame.groupby("level").ogs_seconds.agg(["mean","std"])
    axs[2].bar(a.index,a["mean"],yerr=a["std"],capsize=3,color=[COLORS[0],COLORS[2],"0.65"])
    axs[2].set(ylabel="Serial OGS runtime (s)",title="(c) Computational cost",xticks=[1,2,3],xticklabels=["9,568","76,544","258,336"],xlabel="Number of elements")
    axs[0].legend(loc="upper right",fontsize=11)
    save(fig,"mesh_sensitivity")

    model_pressure_3d()


def model_pressure_3d():
    """Plot saved fields in the same local XYZ system as the borehole figure."""
    # Geometry is the fixed lithological parent grid; refinement is numerical only.
    import pyvista as pv
    mesh=pv.read(gw.MESH_DIR/f"{gw.MESH_PREFIX}_domain.vtu")
    truth_dir=gw.SIMULATION_DIR/"truth"
    reader=pv.PVDReader(truth_dir/"gw.pvd");reader.set_active_time_value(reader.time_values[-1])
    state=reader.read()
    if isinstance(state,pv.MultiBlock):state=state.combine()
    origin=np.array([mesh.bounds[0],mesh.bounds[2],mesh.bounds[4]])
    mesh.points-=origin;state.points-=origin
    plotter=pv.Plotter(shape=(1,2),off_screen=True,window_size=(1800,1000))
    plotter.set_background("white")
    for panel,obj,scalar,title in [(0,mesh,"MaterialIDs","(a) Fixed lithology and refined mesh"),(1,state,"pressure","(b) Pressure at day 50")]:
        plotter.subplot(0,panel);plotter.add_text(title,font_size=22,color="black")
        if panel==0:
            plotter.add_mesh(obj,scalars=scalar,cmap=list(gw.MATERIAL_COLORS[n] for n in gw.OPTIMIZED_MATERIALS),categories=True,show_scalar_bar=False,show_edges=False)
            plotter.add_legend([[f"L{i+1}: {['Fill','Breccia','Agglomerate','Gravel','Silt','Welded tuff','Diabase'][i]}",gw.MATERIAL_COLORS[n]] for i,n in enumerate(gw.OPTIMIZED_MATERIALS)],size=(.43,.26),loc="upper left",face="circle",bcolor="white")
            points=pd.read_csv(gw.RESULTS_DIR/"material_test_points.csv")[["x","y","z"]].to_numpy()-origin
            plotter.add_point_labels(points,[f"L{i+1}" for i in range(7)],point_size=11,font_size=24,text_color="black",always_visible=True,shape_opacity=.7)
        else:
            obj["Pressure (MPa)"]=obj[scalar]/1e6
            plotter.add_mesh(obj,scalars="Pressure (MPa)",cmap="viridis",scalar_bar_args={"title":"Pressure (MPa)","title_font_size":23,"label_font_size":21,"color":"black","position_y":.04,"height":.065,"position_x":.20,"width":.68})
        plotter.add_axes(xlabel="X",ylabel="Y",zlabel="Z",color="black",line_width=3,viewport=(.01,.02,.22,.23))
        plotter.view_isometric();plotter.camera.zoom(.85)
    plotter.screenshot(gw.FIGURES_DIR/"model_pressure_3d.png");plotter.close()


def workflows():
    from publication_schematics import three_methods, local_correction, learning_protocol
    three_methods(gw.FIGURES_DIR)
    local_correction(gw.FIGURES_DIR)
    learning_protocol(gw.FIGURES_DIR)


def benchmark_figure():
    import pyvista as pv
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Patch
    domain=pv.read(gw.MESH_DIR/"two_layer_benchmark"/"two_layer_benchmark_domain.vtu").extract_surface(algorithm="dataset_surface").triangulate()
    state=pv.read(gw.RESULTS_DIR/"two_layer_benchmark_steady.vtu").extract_surface(algorithm="dataset_surface").triangulate()
    frame=pd.read_csv(gw.RESULTS_DIR/"two_layer_benchmark_profile.csv")
    fig=plt.figure(figsize=(9.6,6.5),layout="constrained")
    for index,obj in enumerate((domain,state)):
        ax=fig.add_subplot(2,2,index+1,projection="3d")
        ids=obj.faces.reshape(-1,4)[:,1:];vertices=obj.points[ids]
        if index==0:
            values=vertices[:,:,0].mean(axis=1)
            colors=np.where((values<5)[:,None],np.array(matplotlib.colors.to_rgba(COLORS[0])),np.array(matplotlib.colors.to_rgba(COLORS[1])))
        else:
            values=np.asarray(obj["pressure"])[ids].mean(axis=1)/1e3
            colors=plt.get_cmap("viridis")(Normalize(0,100)(values))
        ax.add_collection3d(Poly3DCollection(vertices,facecolors=colors,edgecolors="none",linewidths=0))
        ax.set(xlim=(0,10),ylim=(0,2),zlim=(0,1),xlabel="",ylabel="",zlabel="",xticks=[],yticks=[],zticks=[])
        ax.text2D(.18,.05,"10 m × 2 m × 1 m",transform=ax.transAxes,fontsize=11)
        ax.set_box_aspect((10,2,1));ax.view_init(elev=24,azim=-62)
        ax.set_title("(a) Two-layer 3-D model" if index==0 else "(b) Steady pressure (kPa)")
        if index==0:ax.legend(handles=[Patch(color=COLORS[0],label="Layer 1"),Patch(color=COLORS[1],label="Layer 2")],loc="upper left",fontsize=10)
        else:fig.colorbar(ScalarMappable(norm=Normalize(0,100),cmap="viridis"),ax=ax,shrink=.55,pad=.04)
    ax=fig.add_subplot(2,2,3)
    ax.plot(frame.x_m,frame.analytical_pressure_pa/1e3,color="black",label="Analytical")
    ax.plot(frame.x_m[::5],frame.ogs_pressure_pa[::5]/1e3,"o",ms=4,mfc="none",label="OGS")
    ax.axvline(5,color="0.7",ls=":");ax.set(xlabel="x (m)",ylabel="Pressure (kPa)",title="(c) Pressure profile");ax.legend(fontsize=10)
    ax=fig.add_subplot(2,2,4)
    ax.plot(frame.x_m,frame.analytical_darcy_flux_m_s*1e6,"k-",label="Analytical")
    ax.plot(frame.x_m[::5],frame.ogs_darcy_flux_m_s[::5]*1e6,"o",mfc="none",ms=4,label="OGS")
    ax.set(xlabel="x (m)",ylabel="Darcy flux (µm/s)",title="(d) Flux continuity",ylim=(1.5,2.1));ax.legend(fontsize=10)
    save(fig,"two_layer_benchmark")


def learning_figures():
    frame=pd.read_csv(gw.RESULTS_DIR/"learning_results.csv")
    fig,axs=plt.subplots(1,2,figsize=(9.6,3.6),layout="constrained")
    for ax,direction,title in zip(axs,["inverse","forward"],["(a) Inverse parameter prediction","(b) Forward response prediction"]):
        metric="external_nrmse" if direction=="inverse" else "external_physical_nrmse"
        sub=frame[(frame.direction==direction)&(frame.tag=="baseline")]
        for arch in ("Ridge","MLP"):
            agg=sub[sub.architecture==arch].groupby("sample_count")[metric].agg(["mean","std"])
            ax.errorbar(agg.index,agg["mean"],yerr=agg["std"],fmt="o-",capsize=3,label=arch,lw=1.3)
        ax.set(title=title,xlabel="Offline OGS samples",ylabel="External normalized RMSE",xscale="log",xticks=[16,32,64,128,256],xticklabels=["16","32","64","128","256"])
        ax.legend();ax.grid(alpha=.18)
    save(fig,"sample_size_effects")
    fig,axs=plt.subplots(1,2,figsize=(9.6,3.7),layout="constrained")
    for ax,direction,title in zip(axs,["inverse","forward"],["(a) Inverse architectures","(b) Forward architectures"]):
        metric="external_nrmse" if direction=="inverse" else "external_physical_nrmse"
        a=frame[(frame.direction==direction)&(frame.sample_count==256)&(frame.tag=="baseline")].groupby("architecture")[metric].agg(["mean","std"]).sort_values("mean")
        ax.bar(np.arange(len(a)),a["mean"],yerr=a["std"],capsize=3,color=COLORS[:len(a)])
        ax.set(xticks=np.arange(len(a)),xticklabels=a.index,ylabel="External normalized RMSE",title=title)
        ax.tick_params(axis="x",labelrotation=28)
    save(fig,"architecture_effects")
    hp=pd.read_csv(gw.RESULTS_DIR/"hpo_results.csv")
    fig,axs=plt.subplots(1,3,figsize=(10.3,3.5),layout="constrained")
    for ax,direction in zip(axs[:2],["inverse","forward"]):
        a=hp[hp.direction==direction].copy();a["epochs"]=a.tag.str.extract(r"e(\d+)$").astype(int)
        for stage in (80,240,700):
            b=a[a.epochs==stage]
            jitter=np.linspace(-.05,.05,len(b))
            ax.scatter(np.log10(stage)+jitter,b.validation_nrmse,alpha=.7,s=22)
        ax.set(xticks=np.log10([80,240,700]),xticklabels=["80","240","700"],xlabel="Maximum training epochs",ylabel="Validation normalized RMSE",title=f"({'a' if direction=='inverse' else 'b'}) {direction.title()} tuning",yscale="log")
    for pos,direction in enumerate(["inverse","forward"]):
        metric="external_nrmse" if direction=="inverse" else "external_physical_nrmse"
        base=frame[(frame.direction==direction)&(frame.architecture=="MLP")&(frame.sample_count==256)&(frame.tag=="baseline")][metric].mean()
        tuned=frame[(frame.direction==direction)&(frame.architecture=="MLP")&(frame.tag=="tuned")][metric].mean()
        axs[2].bar(pos-.17,1,width=.32,color=COLORS[0],label="Baseline" if pos==0 else None)
        axs[2].bar(pos+.17,tuned/base,width=.32,color=COLORS[2],label="Tuned" if pos==0 else None)
    axs[2].set(xticks=[0,1],xticklabels=["Inverse","Forward"],ylabel="External RMSE / baseline RMSE",title="(c) Tuning on unseen samples")
    axs[2].legend();save(fig,"hyperparameter_effects")


def comparisons():
    obs=dict(np.load(gw.RESULTS_DIR/"observations.npz"))
    direct=read("direct_result.json");inverse=read("inverse_result.json");active=read("active_result.json")
    trace=pd.read_csv(gw.RESULTS_DIR/"direct_trace.csv").sort_values("completion_index")
    best=trace.objective.cummin()
    ah=pd.read_csv(gw.RESULTS_DIR/"active_history.csv")
    train=pd.read_csv(gw.RESULTS_DIR/"train_manifest.csv")
    online=pd.read_csv(gw.RESULTS_DIR/"active_manifest.csv")
    same=trace[trace.completion_index<=active["ogs_budget"]]
    matched=trace[trace.objective<=active["objective"]]
    summary={"direct":direct,"inverse":inverse,"active":active,
             "direct_at_active_budget":float(same.objective.min()),
             "direct_first_match_completed":None if matched.empty else int(matched.iloc[0].completion_index),
             "offline_solver_seconds":float(train.seconds.sum()),"direct_solver_seconds":float(trace.seconds.sum()),
             "active_online_solver_seconds":float(online.seconds.sum()),"prediction_median_seconds":read("prediction_timing.json")["median_seconds"]}
    fig,axs=plt.subplots(1,3,figsize=(10.3,3.5),layout="constrained")
    axs[0].step(trace.completion_index,best,where="post",label="Direct OGS-DE")
    axs[0].step(ah.ogs_budget,ah.objective,where="post",label="Forward + refinement",color=COLORS[2],marker="o",ms=3)
    axs[0].scatter([257],[inverse["objective"]],label="Inverse network",color=COLORS[1],marker="D",s=30,zorder=4)
    axs[0].set(yscale="log",xlabel="Completed OGS calls\n(offline included)",ylabel="Best OGS-verified misfit J",title="(a) Physical convergence");axs[0].legend(fontsize=10)
    methods=[direct,inverse,active];labels=["Direct\nOGS-DE","Inverse\nnetwork","Forward +\nrefinement"]
    axs[1].plot(ah['round'],ah.surrogate_objective,'o--',label='Surrogate prediction')
    axs[1].plot(ah['round'],ah.proposal_ogs,'s-',label='OGS candidate evaluation')
    axs[1].set(yscale='log',xticks=ah['round'],xlabel='Correction round',ylabel='Candidate misfit J',title='(b) Candidate verification')
    axs[1].legend(fontsize=9)
    serial=read("serial_evaluation_timing.json")
    times=[serial["serial_ogs_median_seconds"],serial["network_median_seconds"]]
    axs[2].bar([0,1],times,color=[COLORS[0],COLORS[2]])
    axs[2].set(yscale="log",xticks=[0,1],xticklabels=["Serial OGS\n(three inputs)","Forward network\n(same inputs)"],ylabel="Elapsed time per evaluation (s)",title="(c) Response evaluation time")
    for i,t in enumerate(times):axs[2].text(i,t*1.3,f"{t:.3g} s",ha="center",fontsize=8)
    axs[2].set_ylim(min(times)*.4,max(times)*10);save(fig,"method_accuracy_cost")
    truth=gw.TRUE_PARAMETER_VECTOR; span=ms.UPPER-ms.LOWER
    fig,axs=plt.subplots(2,2,figsize=(9.6,6.7),layout="constrained")
    for j,(m,label) in enumerate(zip(methods,["Direct OGS-DE","Inverse network","Forward + refinement"])):
        p=np.array(m["parameters"])
        summary[label+"_parameter_nrmse"]=float(np.sqrt(np.mean(((p-truth)/span)**2)))
        summary[label+"_logk_rmse"]=float(np.sqrt(np.mean((p[:7]-truth[:7])**2)))
        summary[label+"_porosity_rmse"]=float(np.sqrt(np.mean((p[7:]-truth[7:])**2)))
        axs[0,0].plot(range(1,8),p[:7],"o-",label=label,ms=4)
        axs[0,1].plot(range(1,8),p[7:],"o-",label=label,ms=4)
        if j==0:r=dict(np.load(gw.DATASET_DIR/f"direct_{direct['best_launch_index']:05d}.npz"))
        elif j==1:r=dict(np.load(gw.DATASET_DIR/"inverse_selected.npz"))
        else:
            response=np.load(gw.RESULTS_DIR/"active_result.npz")["response"];n=obs["pressure"].size
            r={"pressure":response[:n].reshape(obs["pressure"].shape),"velocity":10**response[n:].reshape(obs["pressure"].shape)}
        axs[1,0].scatter(obs["pressure"][:,1:]/1e6,r["pressure"][:,1:]/1e6,s=15,alpha=.65,label=label)
        axs[1,1].scatter(np.log10(np.maximum(obs["velocity"][:,1:],1e-30)),np.log10(np.maximum(r["velocity"][:,1:],1e-30)),s=15,alpha=.65)
    for ax,t,lab in [(axs[0,0],truth[:7],"log10 intrinsic permeability (m²)"),(axs[0,1],truth[7:],"Porosity")]:
        ax.plot(range(1,8),t,"k--",marker="x",label="Reference",lw=1);ax.set(xlabel="Lithology",ylabel=lab,xticks=range(1,8),xticklabels=[f"L{i}" for i in range(1,8)])
    axs[0,0].set_title("(a) Permeability estimates");axs[0,1].set_title("(b) Porosity estimates")
    handles,legend_labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc="outside upper center",fontsize=10,ncol=4)
    axs[1,0].plot([0,10],[0,10],"k--",lw=.8);axs[1,0].set(xlabel="Observed pressure (MPa)",ylabel="OGS pressure (MPa)",title="(c) Pressure agreement")
    lim=np.log10(np.maximum(obs["velocity"][:,1:],1e-30));lo=float(lim.min())-1;hi=float(lim.max())+1
    axs[1,1].plot([lo,hi],[lo,hi],"k--",lw=.8);axs[1,1].set(xlabel="Observed log10 Darcy speed (m/s)",ylabel="OGS log10 Darcy speed (m/s)",title="(d) Velocity agreement")
    save(fig,"parameters_responses")
    agg=pd.read_csv(gw.RESULTS_DIR/"learning_results.csv")
    efficiency={}
    for d in ["inverse","forward"]:
        metric="external_nrmse" if d=="inverse" else "external_physical_nrmse"
        a=agg[(agg.direction==d)&(agg.architecture=="MLP")&(agg.tag=="baseline")].groupby("sample_count")[metric].mean()
        best_n=int(a.idxmin());eligible=a[a<=1.1*a.min()]
        efficiency[d]={"best_sample_count":best_n,"best_error":float(a.min()),"cost_effective_sample_count":int(eligible.index.min()),
                       "cost_effective_error":float(eligible.iloc[0]),"rule":"smallest tested N within 10 percent of minimum external mean RMSE; descriptive, not used to select the primary inversion"}
    summary["sample_efficiency"]=efficiency
    ms.write_json(gw.RESULTS_DIR/"paper_metrics.json",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--stage",choices=["mesh","learning","comparison","all"],default="all");a=parser.parse_args()
    setup()
    if a.stage in ("mesh","all"):mesh_figures();workflows();benchmark_figure()
    if a.stage in ("learning","all"):learning_figures()
    if a.stage in ("comparison","all"):comparisons()
