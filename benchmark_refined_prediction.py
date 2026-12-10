"""Network timing on exactly the same three inputs as the serial mesh screen."""
import time
import json
import numpy as np
import pandas as pd
import run_refined_mesh_experiments as ex
import mesh_resolution_study as ms
import groundwater_workflow as gw

if __name__=="__main__":
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True,help='Completed inversion study to receive timing results')
    parser.add_argument('--verification',type=Path,required=True,help='Completed run_verification output')
    args=parser.parse_args()
    ms.STUDY=args.study.resolve()
    ex.initialize()
    selected=json.loads((gw.RESULTS_DIR/"selected_models.json").read_text(encoding="utf-8"))["forward"]
    run=ex.restore_forward(selected)
    obs=dict(np.load(gw.RESULTS_DIR/"observations.npz"))
    parameters=[np.load(args.verification/f"r2/results/simulation_dataset/mesh_screen_{i}.npz")["parameters"] for i in range(3)]
    for _ in range(20):ex.objective_response(ex.predict_forward(run,parameters[0]),obs)
    rows=[]
    for i,p in enumerate(parameters):
        for repeat in range(100):
            t=time.perf_counter();ex.objective_response(ex.predict_forward(run,p),obs)
            rows.append({"scenario":i,"repeat":repeat,"seconds":time.perf_counter()-t})
    frame=pd.DataFrame(rows);frame.to_csv(gw.RESULTS_DIR/"serial_prediction_timings.csv",index=False)
    screen=pd.read_csv(args.verification/"mesh_screen.csv");screen=screen[screen.level==2]
    result={"network_median_seconds":float(frame.seconds.median()),"serial_ogs_median_seconds":float(screen.ogs_seconds.median()),
            "evaluation_ratio":float(screen.ogs_seconds.median()/frame.seconds.median()),"network_repeats":300,"ogs_cases":3,
            "ogs_source":"previous serial mesh-screen solver measurements on the identical three parameter vectors",
            "interpretation":"response-evaluation ratio only; not total inversion speedup"}
    ms.write_json(gw.RESULTS_DIR/"serial_evaluation_timing.json",result)
    print(result)
