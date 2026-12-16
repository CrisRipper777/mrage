"""MRAGE Figure 2 V3.3 manuscript finalization. Frozen layout, clarified semantics.
Run from the repo root: python experiments/mrage_figure2_architecture/draw_figure2.py
No model execution, data acquisition or measured schematic weights.
"""
from pathlib import Path
import json, warnings, platform, shutil, hashlib, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, Polygon, FancyArrowPatch, Arc
from PIL import Image, ImageOps, ImageDraw
import pymupdf

ROOT=Path(__file__).resolve().parent
STYLE=json.loads((ROOT/'sources/formal_style.json').read_text(encoding='utf-8'))
MODEL=json.loads((ROOT/'sources/model_figure_constants.json').read_text(encoding='utf-8'))
T,V,C,INK=(STYLE['palette'][k] for k in ('blue','orange','teal','text'))
E=STYLE['expert_colors']; G='#526675'; CT='#397D70'; PALE='#D3DFE7'; NONE='#B2B7BD'
W,H=511.2,309.6
TEXT=[]; FLOWS=[]; SHAPES=[]; BOX_TEXT=[]
RI=[0,.6,0,.4]; RJ=[.35,0,.65,0]; SOURCE=[.35,.5,.15]

def tint(col,amount=.20):
    rgb=np.array(colors.to_rgb(col));return colors.to_hex(rgb*amount+1-amount)

def contrast(col):
    def lum(c):
        a=np.array(colors.to_rgb(c));a=np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
        return float(a@[.2126,.7152,.0722])
    def ratio(a,b):
        x,y=sorted([lum(a),lum(b)]);return (y+.05)/(x+.05)
    white,ink=ratio('white',col),ratio(INK,col)
    if max(white,ink)<4.5:
        return '#101820'
    return 'white' if white>ink else INK

def text(x,y,s,size=8,col=INK,bold=False,ha='center',role='label'):
    if col==C:col=CT
    a=ax.text(x,y,s,fontsize=size,color=col,fontweight='bold' if bold else 'normal',
              va='center',ha=ha,zorder=10)
    a.set_gid('label-%03d'%len(TEXT));TEXT.append((a,role));return a

def line(points,col=G,lw=.75,z=3,dashed=False):
    a=np.asarray(points);ax.plot(a[:,0],a[:,1],color=col,lw=lw,zorder=z,
        linestyle=(0,(2,1.6)) if dashed else '-',solid_capstyle='round')

def arrow(points,col=G,lw=.9,condition=False,src=None,dst=None):
    a=np.asarray(points,float)
    if len(a)>2:line(a[:-1],col,lw,5,condition)
    ax.add_patch(FancyArrowPatch(a[-2],a[-1],arrowstyle='-|>',mutation_scale=6.3,
        color=col,lw=lw,linestyle=(0,(2,1.6)) if condition else '-',shrinkA=0,shrinkB=0,zorder=7))
    FLOWS.append({'source':src,'target':dst,'type':'condition' if condition else 'feature',
                  'points':a.tolist(),'linewidth_pt':lw})

def rect(x,y,w,h,fill='white',edge=PALE,lw=.65,r=1.8,dashed=False,z=2):
    a=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',
        facecolor=fill,edgecolor=edge,lw=lw,linestyle=(0,(2.4,1.8)) if dashed else '-',zorder=z)
    ax.add_patch(a);SHAPES.append(a);return a

def box(x,y,w,h,s,size=8,fill='white',edge=PALE,bold=False,col=INK):
    rect(x,y,w,h,fill,edge);a=text(x+w/2,y+h/2,s,size,col,bold);BOX_TEXT.append((a,(x,y,w,h)))

def dot(x,y,r=2,col=G,filled=False):
    a=Circle((x,y),r,facecolor=col if filled else 'white',edgecolor=col,lw=.8,zorder=6)
    ax.add_patch(a);SHAPES.append(a)

def plus(x,y,r=3.5):dot(x,y,r);text(x,y,'+',9)

def vec(x,y,w=16,h=8,col=T):
    a=Rectangle((x,y),w,h,facecolor=col,edgecolor=col,lw=.6,zorder=6);ax.add_patch(a);SHAPES.append(a)
    for k in range(1,5):line([(x+w*k/5,y),(x+w*k/5,y+h)],'white',.42,6.2)

def matrix(x,y,w=13,h=10,col=T):
    # Rear plate is opaque, and only its top/right edge remains exposed.
    a=Rectangle((x+1.4,y-1.4),w,h,facecolor=tint(col,.12),edgecolor=col,lw=.5,zorder=3.5)
    ax.add_patch(a);SHAPES.append(a)
    a=Rectangle((x,y),w,h,facecolor=tint(col,.25),edgecolor=col,lw=.65,zorder=6)
    ax.add_patch(a);SHAPES.append(a)
    for k in range(1,4):line([(x+w*k/4,y),(x+w*k/4,y+h)],col,.4,6.2)
    line([(x,y+h/2),(x+w,y+h/2)],col,.4,6.2)

def graph(x,y,scale=1,col=G,relation=0,attrs=False):
    p=np.array([[0,8],[12,0],[26,6],[5,24],[24,26]],float)*scale+[x,y]
    es=[[(0,1),(0,3),(1,2),(1,3),(2,4),(3,4)],[(0,2),(0,3),(1,3),(1,4),(2,3)],[(0,1),(0,4),(1,2),(2,4),(3,4)]][relation]
    for a,b in es:line([p[a],p[b]],col,.75)
    for i,(xx,yy) in enumerate(p):
        dot(xx,yy,2.2*scale,col,i==1)
        if attrs:
            line([(xx-2*scale,yy-4*scale),(xx,yy-4*scale)],T,.9)
            rect(xx+scale,yy-5*scale,2*scale,2*scale,'white',V,.55,0,z=6)
    # Target outline is opaque and separate from the topology.
    a=Circle(p[1],4.0*scale,fill=False,edgecolor=col,lw=.5,zorder=6);ax.add_patch(a);SHAPES.append(a)
    return p

def weightbar(x,y,weights,width=70,h=8):
    xx=x
    for i,(wt,col) in enumerate(zip(weights,E)):
        if wt:
            rect(xx,y,width*wt,h,col,'white',.4,0,z=6)
            text(xx+width*wt/2,y+h/2,f'E{i+1}',7.3,contrast(col),True);xx+=width*wt

def overview():
    text(8,8,'Overview',7.8,G,True,ha='left')
    text(44,22,'Multimodal graph',9,bold=True)
    text(185,8,'(A) Adaptive encoding',9,bold=True)
    text(337,8,'(B) Cross-modal enhancement',9,bold=True)
    text(468,8,'Output',9,bold=True)
    graph(13,47.35,1.05,G,0,True)
    rect(55,40,16,10,tint(T,.10),T,.6)
    for j in range(3):line([(58,42+j*2.0),(67-j,42+j*2.0)],T,.65)
    rect(55,70,16,14,tint(V,.1),V,.6)
    ax.add_patch(Polygon([[60,74],[66,74],[65,81],[61,81]],closed=True,facecolor=tint(V,.3),edgecolor=V,lw=.6,zorder=6))
    line([(59,73),(67,73)],V,.65)
    text(63,94,'Coffee',7.2,V,role='annotation')
    text(112,22,'Projection',7.7)
    text(202,20,'Weighted relation integration',7.5)
    text(277,19,'Physical update',7.5)
    text(365,19,'Selective refinement',7.5)
    for m,s,col,other,cy in [('T','V',T,V,45),('V','T',V,T,77)]:
        matrix(83,cy-5,11,10,col);text(88.5,cy+12,rf'$X_{m}$',8,col)
        arrow([(72,cy),(81,cy)],col,.9,src=f'attribute_{m}',dst=f'X_{m}')
        arrow([(96,cy),(103,cy)],col,.9)
        ax.add_patch(Polygon([[105,cy-7],[119,cy-5],[119,cy+5],[105,cy+7]],closed=True,
            facecolor=tint(col,.15),edgecolor=col,lw=.75,zorder=6))
        arrow([(120,cy),(130,cy)],col,.9)
        matrix(132,cy-5,11,10,col);text(138,cy+12,rf'$H_{m}$',8,col)
        for dy,rel in [(-6,'P'),(6,rf'S_{m}')]:
            box(156,cy+dy-5,42,10,rf'AGE$({rel})$',7.5,edge='#A9BFCE')
            arrow([(145,cy),(151,cy),(151,cy+dy),(155,cy+dy)],col,.85,src=f'H_{m}',dst=f'AGE_{m}_{rel}')
            arrow([(198,cy+dy),(205,cy+dy),(205,cy),(213,cy)],col,.85)
        arrow([(145,cy),(147,cy),(147,cy-15),(217,cy-15),(217,cy-4)],col,.8,src=f'H_{m}',dst=f'relation_sum_{m}')
        plus(217,cy);arrow([(221,cy),(228,cy)],col,1)
        vec(230,cy-4,12,8,col);text(236,cy+12,rf'$U_{m}^{{\rm pri}}$',8,col)
        arrow([(243,cy),(259,cy)],col,1)
        box(260,cy-7,34,14,'Update',7.6,fill=tint(C,.08),edge='#ADCABB')
        # Compact opposite-state references, not arrows between collaborative outputs.
        text(277,cy-16,rf'$H_{s}$',7.5,other)
        arrow([(277,cy-11),(277,cy-7)],C,.8,True,src=f'H_{s}',dst=f'physical_update_{m}')
        arrow([(294,cy),(304,cy)],col,1)
        vec(306,cy-4,12,8,col);text(312,cy+12,rf'$U_{m}^{{\rm col}}$',8,col)
        arrow([(319,cy),(342,cy)],col,1)
        box(343,cy-7,45,14,'Refine',7.7,fill=tint(C,.08),edge='#ADCABB')
        text(365,cy-16,rf'${s}\to {m}$',7.4,other)
        arrow([(365,cy-11),(365,cy-7)],C,.8,True,src=f'late_source_{s}',dst=f'refine_{m}')
        arrow([(388,cy),(396,cy)],col,1)
        matrix(398,cy-5,11,10,col);text(404,cy+12,rf'$F_{m}$',8,col)
        arrow([(411,cy),(419,cy),(419,61),(428,61)],col,1,src=f'F_{m}',dst='fusion')
    box(429,47,33,28,'Modality\nfusion',7.7,fill='#F7F9FA',edge='#B3C1CB')
    arrow([(462,61),(470,61)],G,1)
    matrix(472,55,12,12,C);text(478,79,'$Z$',8.5,C)
    # Distinct task glyphs: classified node clusters vs. candidate link.
    arrow([(485,61),(489,61),(489,34),(494,34)],G,.9)
    for xx,yy,col in [(496,27,T),(501,29,T),(496,35,V),(502,37,V)]:dot(xx,yy,1.7,col,True)
    text(498,19,'NC',7.5,bold=True)
    arrow([(489,61),(489,79),(494,79)],G,.9)
    for a,b in [((495,74),(502,76)),((495,74),(496,83))]:line([a,b],G,.75)
    dot(495,74,1.7);dot(502,76,1.7);dot(496,83,1.7)
    line([(502,76),(496,83)],C,1,dashed=True)
    text(498,92,'LP',7.5,bold=True)
    # Keep the task labels clear of the overview/detail boundary.

def adaptive():
    rect(6,104,300,226,'#FCFDFE',PALE,.55)
    text(12,114,'(A) Modality–relation adaptive graph experts',9.5,bold=True,ha='left')
    text(49,130,'Propagation bases',8.5,bold=True)
    text(166,130,'Shared expert bank',9,bold=True)
    text(146,140,'Filter coefficients',7.5)
    text(211,140,'Expert responses',7.5)
    text(272,178,'Weighted sum',8.2,bold=True)
    text(49,141,'Observed topology',7.5)
    graph(28,150,.90,G,0);text(68,158,'$P$',8)
    # Explicit propagation recurrence is clearer than low-alpha concentric rings.
    for k in range(4):
        matrix(14+k*18,181,10,8,T);text(19+k*18,199,rf'$B_{k}$',7.7)
        if k<3:arrow([(25+k*18,185),(31+k*18,185)],G,.8)
    text(49,215,'Feature KNN',7.5)
    graph(19,224,.64,T,1);graph(55,224,.64,V,2)
    text(27,247,r'$S_T$',7.7,T);text(63,247,r'$S_V$',7.7,V)
    # A common bracket and one recurrence apply independently to BOTH S_T and S_V.
    line([(15,251),(15,253),(78,253),(78,251)],G,.55)
    arrow([(46.5,253),(46.5,256)],G,.8,src='semantic_relation_group',dst='semantic_order_range')
    for x,k in [(29,0),(59,1)]:matrix(x-5,258,10,8,G);text(x,276,rf'$B_{k}$',7.7)
    arrow([(36,262),(52,262)],G,.8,src='semantic_B0',dst='semantic_B1')
    # Named per-call port selects one relation, never fuses the two basis sets.
    text(49,288,'Per-context basis',7.5)
    text(49,300,r'$\mathcal{B}^{m,r}$',8,G)
    arrow([(63,300),(89,300)],G,.9,src='current_basis_one_relation',dst='bank_bus')
    line([(89,164),(89,300)],G,.85,z=5)
    rect(101,148,136,111,'white','#A6BDCE',.7,dashed=True)
    coeff=np.array(MODEL['initial_theta'],float);coeff/=np.abs(coeff).sum(1,keepdims=True)+1e-8
    ys=[164,192,220,248]
    for e,(yy,col) in enumerate(zip(ys,E)):
        dot(89,yy,1.1,G,True)
        arrow([(89,yy),(103,yy)],G,.85,src='bank_bus',dst=f'expert_{e+1}')
        dot(111,yy,7,col,True);text(111,yy,f'E{e+1}',8,contrast(col),True)
        line([(123,yy),(168,yy)],G,.6,z=7)
        for k,val in enumerate(coeff[e]):
            a=Rectangle((125+k*10,yy if val<0 else yy-val*22),6.6,abs(val)*22,
                facecolor=col,edgecolor=G if e==0 else col,lw=.3,zorder=6);ax.add_patch(a);SHAPES.append(a)
        arrow_col='#8B98A4' if e==0 else col
        arrow([(170,yy),(196,yy)],arrow_col,.9)
        vec(199,yy-4.5,24,9,col)
        port=[(267.5,197.2),(263.5,201.9),(263.5,208.1),(267.5,212.8)][e]
        arrow([(224,yy),port],arrow_col,.9,src=f'response_{e+1}',dst='weighted_mixture')
    for k in range(4):text(128+k*10,255,str(k),7,G,role='annotation')
    # A compact weighted operator retains separate response and pi_i ports.
    dot(272,205,7.5,C)
    text(272,205,r'$\Sigma_\pi$',10,C)
    arrow([(272,213),(272,230)],C,.95,src='weighted_mixture',dst='R_i')
    vec(264,232,16,8,C);text(272,252,r'$R_i^{m,r}$',8.5,C)
    # Router conditions are legible short labels, not an implementation concatenation.
    text(153,317,'Node & neighborhood\nModality · Relation · C',7.5,G)
    # Router row occupies the remaining clear horizontal band.
    box(117,281,73,22,'Node-wise router\nShared · Top-2',8,bold=True,fill=tint(T,.05),edge='#A6BDCE')
    # Conditions are named ports: T/P identifies the common context of both nodes.
    arrow([(153,307),(153,304)],G,.8,True,src='node_neighborhood_modality_relation_C',dst='shared_router')
    for yy,node,weights in [(281,'$i$',RI),(295,'$j$',RJ)]:
        line([(190,292),(198,292),(198,yy+4),(200,yy+4)],G,.85)
        text(204,yy+4,node,7.7);arrow([(209,yy+4),(213,yy+4)],G,.85)
        weightbar(214,yy,weights,70,8)
    # Matching pi_i reference ports replace the long wraparound control wire.
    arrow([(285,285),(290,285)],C,.85,True,src='routing_i',dst='pi_i_reference')
    text(297,285,r'$\pi_i$',8.3,C)
    text(294,193,r'$\pi_i$',8.3,C)
    arrow([(294,199),(294,205),(280,205)],C,.85,True,
          src='pi_i_reference',dst='weighted_mixture')

def enhancement():
    rect(316,104,189,226,'#FCFEFD','#D5E3DA',.55)
    text(322,114,'(B) Cross-modal context enhancement',9.5,bold=True,ha='left')
    text(324,130,'Topology-guided collaboration',8.5,bold=True,ha='left')
    graph(331,148,.74,V,0);text(350,177,r'$H_s\ ;P$',7.8,V)
    arrow([(353,158),(366,158)],C,.9,src='H_s_physical_neighborhood',dst='C')
    vec(368,154,14,8,C);text(375,175,'$C$',8,C)
    rect(394,138,103,38,tint(C,.045),'#AFCABB',.65)
    text(445,146,'Shared AGE (A)',8.5,bold=True)
    text(445,157,r'$\widetilde B_1=B_1+\beta C$',7.8)
    text(445,168,'Routing conditioned on C',7.7)
    arrow([(383,158),(389,158),(389,157),(395,157)],C,.85,True,src='C',dst='shared_AGE_basis')
    arrow([(389,158),(389,168),(395,168)],C,.85,True,src='C',dst='shared_AGE_router')
    text(420,188,r'$H_m,B^P$',7.7,T)
    arrow([(420,182),(420,176)],T,.85,src='original_Hm_physical_bases',dst='shared_AGE')
    arrow([(485,176),(485,181)],C,.9,src='shared_AGE',dst='new_physical_contribution')
    vec(478,183,14,7,C);text(460,186,r'$D_{m,P}^{\rm col}$',7.5,C)
    text(411,201,r'$U_m^{\rm col}=U_m^{\rm pri}+D_{m,P}^{\rm col}-D_{m,P}^{\rm pri}$',8.3)
    line([(324,211),(497,211)],'#D5E3DA',.5)
    text(324,225,'Semantic-guided selective refinement',8.5,bold=True,ha='left')
    text(350,236,r'$U_s^{\rm pri}$',7.5,V)
    dot(342,248,3,V,True);text(342,248,'i',7,INK,True)
    dot(358,248,3,T,False);text(358,248,'i',7,T,True)
    arrow([(345.5,248),(354,248)],C,.85)
    text(418,236,r'$H_s,U_s^{\rm pri};S_s$',7.5,V)
    line([(403.5,244),(413.5,241),(415.5,252)],V,.75)
    for point in [(403.5,244),(413.5,241),(415.5,252)]:
        dot(*point,2,V,True);arrow([point,(427.5,248)],C,.8)
    dot(430.5,248,2.5,T)
    text(481,248,r'$\varnothing$',16,G)
    text(350,263,'Same-node',7.5);text(418,263,'Semantic neighbor',7.5);text(481,263,'None',7.5)
    # One functional envelope abstracts normalization, candidate mixing,
    # acceptance and target-conditioned control; only external I/O is drawn.
    rect(352,275,145,34,tint(C,.035),'#AFCABB',.6)
    text(424.5,283,'Adaptive source allocation',7.7)
    xx=365
    for weight,col in zip(SOURCE,[T,V,NONE]):
        rect(xx,290,118*weight,6,col,'white',.4,0,z=6);xx+=118*weight
    text(424.5,302,'Gated & bounded update',7.7)
    arrow([(361.5,248),(371,248),(371,274)],C,.85,src='same_node_source',dst='unified_refinement')
    arrow([(434,248),(451,248),(451,274)],C,.85,src='semantic_neighbor_source',dst='unified_refinement')
    arrow([(481,269),(481,274)],G,.8,True,src='none_option',dst='unified_refinement')
    # One target input branches into a conditioning port and a real residual bypass.
    text(330,291,r'$U_m^{\rm col}$',7.7,T)
    line([(338,291),(342,291)],T,.85)
    dot(342,291,1.2,T,True)
    arrow([(342,291),(351,291)],T,.8,True,src='target_Ucol',dst='unified_refinement')
    arrow([(342,291),(342,322),(447.5,322)],T,.85,src='target_Ucol',dst='residual_addition')
    arrow([(452,309),(452,318)],C,.95,src='unified_refinement',dst='residual_addition')
    text(464,315,r'$\Delta_m$',7.7,C)
    plus(452,322);arrow([(456,322),(470,322)],C,.95,src='residual_addition',dst='F_m')
    vec(472,318,13,8,C);text(493,322,r'$F_m$',8.2,C)


def export(fig):
    fig.canvas.draw();ren=fig.canvas.get_renderer();inv=ax.transData.inverted();ext=[];outside=[];over=[];boxover=[]
    for a,role in TEXT:
        b=a.get_window_extent(ren);p=inv.transform([[b.x0,b.y0],[b.x1,b.y1]])
        bb=[min(p[:,0]),min(p[:,1]),max(p[:,0]),max(p[:,1])]
        ext.append({'text':a.get_text(),'fontsize_pt':a.get_fontsize(),'role':role,'bbox_pt':[float(x) for x in bb]})
        if bb[0]<0 or bb[1]<0 or bb[2]>W or bb[3]>H:outside.append(a.get_text())
    for i,a in enumerate(ext):
        for b in ext[i+1:]:
            aa,bb=a['bbox_pt'],b['bbox_pt'];dx=min(aa[2],bb[2])-max(aa[0],bb[0]);dy=min(aa[3],bb[3])-max(aa[1],bb[1])
            if dx>.9 and dy>1.4:over.append([a['text'],b['text'],round(dx*dy,2)])
    for a,(x,y,w,h) in BOX_TEXT:
        b=inv.transform([[a.get_window_extent(ren).x0,a.get_window_extent(ren).y0],[a.get_window_extent(ren).x1,a.get_window_extent(ren).y1]])
        if min(b[:,0])<x-.2 or max(b[:,0])>x+w+.2 or min(b[:,1])<y-.5 or max(b[:,1])>y+h+.5:boxover.append(a.get_text())
    qadir=ROOT/'qa';qadir.mkdir(exist_ok=True)
    # Measure the real artists, rather than trusting intended drawing coordinates.
    aligned=[]
    for m,col,cy in [('T',T,45),('V',V,77)]:
        for name,x,w,h in [('attribute',55,16,10 if m=='T' else 14),('X',83,11,10),('H',132,11,10),('private',230,12,8),('collaborative',306,12,8),('final',398,11,10)]:
            shapes=[p for p in SHAPES if hasattr(p,'get_x') and abs(p.get_x()-x)<1e-7 and abs(p.get_width()-w)<1e-7 and abs(p.get_height()-h)<1e-7 and abs(p.get_y()+h/2-cy)<1e-7]
            assert len(shapes)==1,(m,name)
            center=shapes[0].get_y()+h/2
            aligned.append({'modality':m,'object':name,'measured_center_y_pt':center,'row_y_pt':cy})
    branches=[e for e in FLOWS if e['source']=='bank_bus' and str(e['target']).startswith('expert_')]
    assert len(branches)==4
    assert len({round(e['points'][-1][0]-e['points'][0][0],8) for e in branches})==1
    rows=[]
    for yy in [164,192,220,248]:
        circles=[p for p in SHAPES if isinstance(p,Circle) and np.allclose(p.center,(111,yy)) and p.radius==7]
        responses=[p for p in SHAPES if isinstance(p,Rectangle) and p.get_x()==199 and p.get_width()==24 and abs(p.get_y()+p.get_height()/2-yy)<1e-7]
        zeros=[l for l in ax.lines if list(l.get_xdata())==[123,168] and list(l.get_ydata())==[yy,yy]]
        assert len(circles)==len(responses)==len(zeros)==1
        rows.append({'expert_center_y_pt':yy,'zero_baseline_y_pt':float(zeros[0].get_ydata()[0]),'response_center_y_pt':responses[0].get_y()+responses[0].get_height()/2})
    (qadir/'alignment_audit.json').write_text(json.dumps({'version':'V3.3 Finalization','overview':aligned,'expert_rows':rows,'input_branch_lengths_pt':[e['points'][-1][0]-e['points'][0][0] for e in branches],'bank_bus_gap_pt':12,'semantic_order_organization':'Two relations under a shared bracket, one 0-to-1 range, independent contexts'},indent=2),encoding='utf-8')
    (qadir/'layout_audit.json').write_text(json.dumps({'version':'V3.3 Finalization','outside_canvas':outside,'text_bbox_overlap_candidates':over,'box_text_overflow':boxover,'text_object_count':len(ext),'alphabetic_runs':len(re.findall(r'[a-zA-Z]+',re.sub(r'\\[a-zA-Z]+',' ',' '.join(o['text'] for o in ext)))),'detailed_label_coordinates':'not included in publication package'},indent=2),encoding='utf-8')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig.savefig(ROOT/'figure2_manuscript.svg',metadata={'Date':None,'Title':'MRAGE Figure 2 V3.3 Finalization'})
        fig.savefig(ROOT/'figure2_manuscript.pdf',metadata={'CreationDate':None,'ModDate':None,'Title':'MRAGE Figure 2 V3.3 Finalization'})
        fig.savefig(ROOT/'figure2_manuscript.png',dpi=600);fig.savefig(qadir/'figure2_large_preview.png',dpi=200)
    for suffix in ['pdf','svg','png']:shutil.copyfile(ROOT/('figure2_manuscript.'+suffix),ROOT/('figure2.'+suffix))
    im=Image.open(ROOT/'figure2.png');read=im.resize((710,round(im.height*710/im.width)),Image.Resampling.LANCZOS)
    read.save(ROOT/'figure2_reading_size.png');ImageOps.grayscale(read).save(qadir/'figure2_grayscale.png')
    doc=pymupdf.open(ROOT/'figure2.pdf');page=doc[0];page.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False).save(qadir/'figure2_pdf_preview.png')
    for versions,filename in [(['v3_3','current'],'figure2_v3_3_manuscript_comparison.png')]:
        images=[read.convert('RGB') if ver=='current' else Image.open(ROOT/'history'/ver/'figure2_reading_size.png').convert('RGB') for ver in versions]
        cmp=Image.new('RGB',(730*len(images)-20,max(i.height for i in images)+30),'white');d=ImageDraw.Draw(cmp)
        for n,(imc,ver) in enumerate(zip(images,versions)):
            cmp.paste(imc,(730*n,25));d.text((730*n+6,6),'V3.3 Finalization' if ver=='current' else 'V3.3 original',fill=INK)
        cmp.save(qadir/filename)
    page.get_pixmap(matrix=pymupdf.Matrix(4,4),clip=pymupdf.Rect(316,218,505,330),alpha=False).save(qadir/'figure2_late_detail.png')
    old_detail=Image.open(ROOT/'history/v3_3/qa/figure2_late_detail.png').convert('RGB')
    detail=Image.open(qadir/'figure2_late_detail.png').convert('RGB')
    detail_cmp=Image.new('RGB',(old_detail.width+detail.width+20,max(old_detail.height,detail.height)+30),'white')
    detail_cmp.paste(old_detail,(0,25));detail_cmp.paste(detail,(old_detail.width+20,25));dd=ImageDraw.Draw(detail_cmp)
    dd.text((6,6),'V3.3 original',fill=INK);dd.text((old_detail.width+26,6),'V3.3 Finalization',fill=INK)
    detail_cmp.save(qadir/'figure2_v3_3_manuscript_detail_comparison.png')
    fonts=[{'basefont':f[3],'embedded':bool(doc.extract_font(f[0])[3])} for f in page.get_fonts(full=True)]
    opacity=[a.get_alpha() for a in ax.patches if a.get_alpha() not in (None,1.0)]
    q={'version':'V3.3 Finalization','status':'manuscript-final-candidate','width_inches':W/72,'height_inches':H/72,'png_px':list(im.size),'reading_png_px':list(read.size),'png_dpi':list(im.info['dpi']),
       'pdf_page_pt':list(page.rect),'pdf_fonts':fonts,'pdf_raster_image_count':len(page.get_images()),'warnings':[str(w.message) for w in caught],
       'outside_canvas':outside,'box_text_overflow':boxover,'text_bbox_overlap_candidates':over,'nonopaque_scientific_shapes':opacity,
       'canonical_pdf_equal_manuscript':(ROOT/'figure2.pdf').read_bytes()==(ROOT/'figure2_manuscript.pdf').read_bytes(),
       'expert_palette':E,'expert_label_foregrounds':[contrast(c) for c in E],'routing_i':RI,'routing_j':RJ,'source_weights':SOURCE,'all_schematic_values':'illustrative, not measured',
       'final_insertion_approved':False,'python':platform.python_version(),'matplotlib':matplotlib.__version__}
    (qadir/'export_qa.json').write_text(json.dumps(q,indent=2),encoding='utf-8')
    # Publication summary only. Detailed edge records remain in memory for
    # reproducible checks and may be retained separately in a local audit.
    (qadir/'dataflow_audit.json').write_text(json.dumps({'version':'V3.3 Finalization','kind':'drawing_arrow_summary','feature_arrows':sum(e['type']=='feature' for e in FLOWS),'condition_arrows':sum(e['type']=='condition' for e in FLOWS),'detailed_edge_records':'not included in publication package','verification':'verify_figure2.py checks actual drawing objects in memory'},indent=2),encoding='utf-8')

    log=json.dumps({k:val for k,val in q.items() if k!='pdf_fonts'},indent=2)
    (qadir/'execution_log.txt').write_text(log+'\n',encoding='utf-8')
    print(log)

def build_figure():
    global ax,H
    TEXT.clear();FLOWS.clear();SHAPES.clear();BOX_TEXT.clear()
    # First layout is rendered for autonomous inspection before final packing.
    H=338.4
    font=next(n for n in STYLE['font_priority'] if any(f.name==n for f in font_manager.fontManager.ttflist))
    plt.rcParams.update({'font.family':font,'mathtext.fontset':'stix','font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'mrage-figure2-manuscript','figure.facecolor':'white','text.color':INK})
    fig=plt.figure(figsize=(7.1,4.7),dpi=150);ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(H,0));ax.axis('off')
    overview();adaptive();enhancement()
    return fig

def main():
    fig=build_figure();export(fig);plt.close(fig)

if __name__=='__main__':main()
