"""Generate learning and inversion figures in a separate output directory."""
import argparse
import shutil
from pathlib import Path
import mesh_resolution_study as ms
import groundwater_workflow as gw
import make_refined_figures as figures

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=ms.STUDY)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    if out.exists():p.error('Use a new output directory')
    shutil.copytree(a.study/'r2/results',out/'r2/results')
    ms.STUDY=out;ms.configure(2)
    figures.learning_figures();figures.comparisons()
    print(gw.FIGURES_DIR)

if __name__=='__main__':main()
