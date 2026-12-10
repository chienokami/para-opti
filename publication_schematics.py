"""Portable outlined SVG diagrams with box-attached orthogonal connectors.

No solver calls and no fitted results are changed here. SVG text is outlined
at export, so viewers never substitute fonts or recompute letter spacing.
"""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as MplPath

BLUE='#EAF0F7';GREEN='#E9F3EE';ORANGE='#F9EDE2'

class Diagram:
    def __init__(self, size, limits):
        self.fig,self.ax=plt.subplots(figsize=size)
        self.fig.subplots_adjust(left=.025,right=.975,bottom=.025,top=.975)
        self.ax.set(xlim=(0,limits[0]),ylim=(0,limits[1]));self.ax.axis('off')
        self.nodes={};self.edges=[];self.labels=[]

    def box(self,key,x,y,w,h,label,color=BLUE,fontsize=10):
        patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.045',
                            fc=color,ec='#59636D',lw=.8)
        self.ax.add_patch(patch)
        text=self.ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fontsize,linespacing=1.2)
        self.nodes[key]=(patch,text);self.labels.append(text)
        return key

    def label(self,x,y,text,**kwargs):
        label=self.ax.text(x,y,text,**kwargs);self.labels.append(label);return label

    def port(self,key,side):
        patch,_=self.nodes[key];x,y=patch.get_x(),patch.get_y();w,h=patch.get_width(),patch.get_height()
        return {'top':(x+w/2,y+h),'bottom':(x+w/2,y),'left':(x,y+h/2),'right':(x+w,y+h/2)}[side]

    def connect(self,source,target,start='bottom',end='top',via=(),color='#53616A'):
        points=[self.port(source,start),*via,self.port(target,end)]
        # Ports are derived from the actual rectangles, never duplicated constants.
        path=MplPath(points,[MplPath.MOVETO]+[MplPath.LINETO]*(len(points)-1))
        arrow=FancyArrowPatch(path=path,arrowstyle='->',mutation_scale=10,lw=1,color=color,
                              capstyle='butt',joinstyle='miter',zorder=1)
        self.ax.add_patch(arrow)
        self.edges.append((source,target,start,end,points))

    def save(self,directory,name):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        self.fig.canvas.draw();r=self.fig.canvas.get_renderer()
        boxes={key:patch.get_window_extent(r) for key,(patch,_) in self.nodes.items()}
        for key,(_,text) in self.nodes.items():
            a=boxes[key];b=text.get_window_extent(r)
            assert b.x0>a.x0+3 and b.x1<a.x1-3 and b.y0>a.y0+3 and b.y1<a.y1-3,('overflow',name,key)
        visible=[(t,t.get_window_extent(r)) for t in self.labels]
        for i,(t,b) in enumerate(visible):
            for u,c in visible[i+1:]:assert not b.overlaps(c),('text collision',name,t.get_text(),u.get_text())
        for src,dst,side1,side2,points in self.edges:
            assert points[0]==self.port(src,side1) and points[-1]==self.port(dst,side2)
            for a,b in zip(points,points[1:]):
                assert a[0]==b[0] or a[1]==b[1],('nonorthogonal',name,src,dst)
                pixel=self.ax.transData.transform([a,b])
                segment=MplPath(pixel)
                for text,bounds in visible:
                    assert not segment.intersects_bbox(bounds.padded(1),filled=False),('arrow crosses text',name,src,dst,text.get_text())
                for key,bounds in boxes.items():
                    if key not in (src,dst):
                        assert not segment.intersects_bbox(bounds.padded(-1),filled=True),('arrow crosses box',name,src,dst,key)
        with plt.rc_context({'svg.fonttype':'path','font.family':'DejaVu Sans'}):
            for ext in ('svg','png','pdf'):
                self.fig.savefig(directory/f'{name}.{ext}',dpi=320,facecolor='white')
        root=ET.parse(directory/f'{name}.svg').getroot()
        assert not root.findall('.//{http://www.w3.org/2000/svg}text')
        report={'boxes':len(boxes),'connectors':len(self.edges),'text_inside_boxes':True,
                'no_text_collisions':True,'no_connector_text_or_unrelated_box_intersections':True,
                'ports_attached_to_box_edges':True,'svg_live_text_nodes':0,
                'labels':[t.get_text() for t in self.labels]}
        (directory/f'{name}_layout_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        plt.close(self.fig);return report

def three_methods(directory):
    d=Diagram((8.2,6.6),(11,7.4))
    d.box('shared',.3,6.55,10.35,.65,'Fixed 3-D lithology | 14 parameters | 7 observation points\nShared bounds, synthetic observations and OGS misfit',fontsize=10)
    titles=['A  Direct OGS-DE','B  Inverse network','C  Forward refinement']
    labels=[['DE proposes parameters','Run OGS for each candidate\nExtract pressure and flow','Compute physical misfit\nUpdate the DE population','Best completed OGS run\nStop at solver-call budget'],
            ['Save Sobol OGS pairs\nResponses → parameters','Train inverse network\nSelect by validation','Input observed response\nPredict parameter vector','Verify once with OGS\nReport physical misfit'],
            ['Reuse saved OGS pairs\nParameters → responses','Train forward network\nRun DE on the surrogate','OGS-check the candidate\nAdd 28 local axis samples','Local Ridge → DE → OGS\nAccept actual improvement']]
    for col,(x,color) in enumerate(zip([.3,3.85,7.4],[BLUE,ORANGE,GREEN])):
        d.label(x+1.5,6.10,titles[col],ha='center',va='center',fontsize=10,weight='bold')
        for row,y in enumerate([4.95,3.65,2.35,1.05]):
            d.box(f'{col}-{row}',x,y,3,.85,labels[col][row],color,9.5)
            if row:d.connect(f'{col}-{row-1}',f'{col}-{row}')
        # Shared conditions apply to all paths; no arrow through lane titles.
    s=d.port('2-3','right');t=d.port('2-2','right')
    d.connect('2-3','2-2','right','right',via=[(10.78,s[1]),(10.78,t[1])],color='#35826B')
    d.label(5.5,.38,'Physical convergence uses completed OGS runs; offline samples count toward cost.',ha='center',fontsize=9)
    return d.save(directory,'three_methods_workflow')

def local_correction(directory):
    d=Diagram((9.2,5.25),(10,6))
    d.label(.2,5.75,'Global initialization',fontsize=12,weight='bold')
    d.box('train',.2,4.65,2.7,.75,'256 saved OGS pairs\nTrain the forward network')
    d.box('search',3.65,4.65,2.7,.75,'DE on the fixed network\nOne global candidate')
    d.box('check',7.1,4.65,2.7,.75,'OGS: stop if J ≤ 0.0001\nElse set verified center',GREEN)
    d.connect('train','search','right','left');d.connect('search','check','right','left')
    d.label(.2,4.12,'Local correction at each round',fontsize=12,weight='bold')
    d.box('axis',.2,2.75,2.7,.95,'Perturb 14 coordinates\n28 axis points\nRun OGS at every point',GREEN)
    d.box('ridge',3.65,2.75,2.7,.95,'Center + 28 responses\nFit a local Ridge model\nDE proposes one update',ORANGE)
    d.box('evaluate',7.1,2.75,2.7,.95,'Run OGS for the update\nCompare with the center\nand all 28 axis points',GREEN)
    d.connect('axis','ridge','right','left');d.connect('ridge','evaluate','right','left')
    s=d.port('check','bottom');t=d.port('axis','top')
    d.connect('check','axis',via=[(s[0],3.91),(t[0],3.91)])
    d.box('accept',7.1,1.04,2.7,1.15,'Keep the lowest OGS misfit\nUpdate center and radius\nStop at J ≤ 0.0001\nor after 8 rounds',GREEN)
    d.connect('evaluate','accept')
    s=d.port('accept','left');t=d.port('axis','bottom')
    d.connect('accept','axis','left','bottom',via=[(t[0],s[1])],color='#35826B')
    d.label(4.1,1.85,'Continue if the stopping rule is unmet',ha='center',fontsize=9,color='#35826B')
    d.label(.2,.58,'The global network stays fixed; only the local Ridge model is rebuilt.',fontsize=9.5)
    d.label(.2,.20,'Physical cost: 256 offline + 1 initialization + 29 per completed local round.',fontsize=9.5)
    return d.save(directory,'local_correction_scheme')

def learning_protocol(directory):
    d=Diagram((9.2,3.5),(10,4))
    for key,x,label in [('data',.2,'256 saved Sobol OGS pairs\nNested sample sizes\n16 / 32 / 64 / 128 / 256'),('split',3.65,'Training / validation split\nn_val=max(4,round(0.2N))\nSeeds: 11, 23, 37'),('scale',7.1,'Training-only scaling\nFit on training data\nSelect on validation data')]:
        d.box(key,x,2.65,2.7,1.05,label,BLUE,9.5)
    for key,x,label,color in [('test',.2,'32 independent OGS cases\nSeparate Sobol seed\nExternal test only',ORANGE),('report',3.65,'Report external errors\nSample size / architecture\nHyperparameter effects',ORANGE),('locked',7.1,'Lock the selected model\nRun the inversion\nVerify parameters with OGS',GREEN)]:
        d.box(key,x,.85,2.7,1.05,label,color,9.5)
    d.connect('data','split','right','left');d.connect('split','scale','right','left')
    d.connect('test','report','right','left');d.connect('scale','locked')
    a=d.port('scale','bottom');b=d.port('report','top')
    d.connect('scale','report',via=[(a[0],2.28),(b[0],2.28)])
    d.label(5,.25,'External test data and the inversion target never enter model selection.',ha='center',fontsize=9.5)
    return d.save(directory,'learning_protocol')

def geology_chain(directory):
    d=Diagram((9.2,4.6),(10,5.5))
    data=[('logs',.2,4.1,'57 borehole interval logs\nRepeated lithologies retained',BLUE),('geo',3.65,4.1,'Categorical RBF model\nHorizontal base: −78.81 m',BLUE),('physics',7.1,4.1,'Seven lithologies\n14 hydraulic parameters',BLUE),('library',7.1,2.45,'Sobol parameters → OGS\nSaved parameter–response pairs',GREEN),('learning',3.65,2.45,'Forward / inverse learning\nInternal model selection',GREEN),('search',.2,2.45,'Global forward surrogate + DE\nLocal Ridge + OGS verification',ORANGE),('report',.2,.8,'Report physical misfit\nCount actual OGS calls',ORANGE)]
    for key,x,y,t,c in data:d.box(key,x,y,2.7,.85,t,c,9.5)
    d.connect('logs','geo','right','left');d.connect('geo','physics','right','left');d.connect('physics','library')
    d.connect('library','learning','left','right');d.connect('learning','search','left','right');d.connect('search','report')
    d.label(4,.95,'Fixed geological interpretation;\nsynthetic hydraulic observations.',fontsize=10)
    return d.save(directory,'borehole_surrogate_chain')

def all_schematics(directory):
    return {f.__name__:f(directory) for f in (three_methods,local_correction,learning_protocol,geology_chain)}

if __name__=='__main__':
    all_schematics(Path(__file__).resolve().parent/'paper/svg_revision_20260916/figures')
