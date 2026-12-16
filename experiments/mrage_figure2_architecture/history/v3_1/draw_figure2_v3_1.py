"""MRAGE Figure 2 V3.1. Direct refinement of the archived, reproduced V3.
Run from the repo root: python experiments/mrage_figure2_architecture/draw_figure2.py
No model execution, data acquisition or measured schematic weights.
"""
from pathlib import Path
import json, warnings, platform, shutil, hashlib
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
E=STYLE['expert_colors']; G='#667987'; PALE='#D9E3EA'; NONE='#B2B7BD'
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
    text(44,8,'Multimodal graph',9,bold=True)
    text(185,8,'A  Adaptive encoding',9,bold=True)
    text(337,8,'B  Cross-modal enhancement',9,bold=True)
    text(468,8,'Output',9,bold=True)
    graph(13,34,1.05,G,0,True)
    rect(55,28,16,10,tint(T,.10),T,.6)
    for j in range(3):line([(58,31+j*2.3),(67-j,31+j*2.3)],T,.65)
    rect(55,46,16,13,tint(V,.1),V,.6)
    ax.add_patch(Polygon([[60,50],[66,50],[65,56],[61,56]],closed=True,facecolor=tint(V,.3),edgecolor=V,lw=.6,zorder=6))
    line([(59,49),(67,49)],V,.65)
    text(63,67,'coffee',7.2,V,role='annotation')
    text(111,22,'Projection',7.7)
    text(211,20,'Relation integration',7.5)
    text(275,19,'Physical update',7.5)
    text(365,19,'Selective refinement',7.5)
    for m,s,col,other,cy in [('T','V',T,V,45),('V','T',V,T,77)]:
        matrix(83,cy-5,11,10,col);text(88.5,cy+12,rf'$X_{m}$',8,col)
        arrow([(72,33 if m=='T' else 52),(77,33 if m=='T' else 52),(77,cy),(81,cy)],col,.85)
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
        arrow([(243,cy),(251,cy)],col,1)
        box(253,cy-7,34,14,'Update',7.6,fill=tint(C,.08),edge='#ADCABB')
        # Compact opposite-state references, not arrows between collaborative outputs.
        text(269,cy-16,rf'$H_{s}$',7.5,other)
        arrow([(269,cy-11),(269,cy-7)],C,.8,True,src=f'H_{s}',dst=f'physical_update_{m}')
        arrow([(287,cy),(296,cy)],col,1)
        vec(298,cy-4,12,8,col);text(304,cy+12,rf'$U_{m}^{{\rm col}}$',8,col)
        arrow([(311,cy),(342,cy)],col,1)
        box(343,cy-7,45,14,'Refine',7.7,fill=tint(C,.08),edge='#ADCABB')
        text(365,cy-16,rf'$H_{s},U_{s}^{{\rm pri}},S_{s}$',7.4,other)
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
    text(14,114,'A  Modality–relation adaptive graph experts',9.5,bold=True,ha='left')
    text(49,130,'Propagation bases',8.5,bold=True)
    text(166,130,'Shared expert bank',9,bold=True)
    text(146,140,'Filter coefficients',7.5)
    text(215,140,'Expert responses',7.5)
    text(272,177,'Weighted\nmixture',8.2,bold=True)
    text(49,141,'Observed topology',7.5)
    graph(28,150,.90,G,0);text(68,158,'$P$',8)
    # Explicit propagation recurrence is clearer than low-alpha concentric rings.
    for k in range(4):
        matrix(14+k*18,181,10,8,T);text(19+k*18,199,rf'$B_{k}$',7.7)
        if k<3:arrow([(25+k*18,185),(31+k*18,185)],G,.8)
    text(49,215,'Feature KNN',7.5)
    graph(19,224,.64,T,1);graph(55,224,.64,V,2)
    text(27,247,r'$S_T$',7.7,T);text(63,247,r'$S_V$',7.7,V)
    for x,k in [(29,0),(59,1)]:matrix(x-5,255,10,8,T);text(x,272,rf'$B_{k}$',7.7)
    # Named per-call port selects one relation, never fuses the two basis sets.
    text(49,280,'Current basis',7.5)
    vec(41,287,16,8,T)
    text(49,305,r'$\mathcal{B}^{m,r}$',8)
    arrow([(59,291),(95,291)],G,.9,src='current_basis_one_relation',dst='bank_bus')
    line([(95,160),(95,291)],G,.8,z=5)
    rect(101,148,136,111,'white','#A6BDCE',.7,dashed=True)
    coeff=np.array(MODEL['initial_theta'],float);coeff/=np.abs(coeff).sum(1,keepdims=True)+1e-8
    ys=[164,192,220,248]
    for e,(yy,col) in enumerate(zip(ys,E)):
        arrow([(95,yy),(103,yy)],G,.85,src='bank_bus',dst=f'expert_{e+1}')
        dot(111,yy,7,col,True);text(111,yy,f'E{e+1}',8,contrast(col),True)
        line([(123,yy),(168,yy)],G,.6,z=7)
        for k,val in enumerate(coeff[e]):
            a=Rectangle((125+k*10,yy if val<0 else yy-val*22),6.6,abs(val)*22,
                facecolor=col,edgecolor=G if e==0 else col,lw=.3,zorder=6);ax.add_patch(a);SHAPES.append(a)
        arrow([(170,yy),(196,yy)],col,.9)
        vec(199,yy-4.5,24,9,col)
        arrow([(224,yy),(264,205)],col,.95,src=f'response_{e+1}',dst='weighted_mixture')
    for k in range(4):text(128+k*10,255,str(k),7,G,role='annotation')
    text(184,268,'Residual transform',7.5,G)
    line([(180,259),(180,263)],G,.65)
    # A compact weighted operator retains separate response and pi_i ports.
    dot(272,205,7.5,C)
    text(272,205,r'$\Sigma_\pi$',10,C)
    arrow([(272,213),(272,230)],C,.95,src='weighted_mixture',dst='R_i')
    vec(264,232,16,8,C);text(272,252,r'$R_i^{m,r}$',8.5,C)
    # Router conditions are legible short labels, not an implementation concatenation.
    text(156,315,'Node / neighborhood · Modality · Relation · C',7.4,G)
    # Router row occupies the remaining clear horizontal band.
    box(117,280,73,21,'Node-wise Router\nShared · Top-2',8,bold=True,fill=tint(T,.07),edge='#A6BDCE')
    # Conditions are named ports: T/P identifies the common context of both nodes.
    arrow([(110,311),(110,291),(116,291)],G,.9,src='node_neighborhood_modality_relation_C',dst='shared_router')
    for yy,node,weights in [(281,'$i$',RI),(295,'$j$',RJ)]:
        arrow([(190,290.5),(196,290.5),(196,yy+4),(212,yy+4)],G,.85)
        text(204,yy-1,node,7.7);weightbar(214,yy,weights,70,8)
    # Matching pi_i reference ports replace the long wraparound control wire.
    arrow([(285,285),(290,285)],C,.85,True,src='routing_i',dst='pi_i_reference')
    text(297,285,r'$\pi_i$',7.7,C)
    text(294,193,r'$\pi_i$',7.7,C)
    arrow([(294,199),(294,205),(280,205)],C,.85,True,
          src='pi_i_reference',dst='weighted_mixture')
    text(156,326,'Per modality–relation context · same context for nodes i and j',7,G,role='annotation')

def enhancement():
    rect(316,104,189,226,'#FDFEFD','#D8E5DD',.55)
    text(324,114,'B  Cross-modal context enhancement',9.5,bold=True,ha='left')
    text(324,130,'Topology-guided collaboration',8.5,bold=True,ha='left')
    graph(331,148,.74,V,0);text(350,177,r'$H_s\ ;P$',7.8,V)
    arrow([(353,158),(366,158)],C,.9,src='H_s_physical_neighborhood',dst='C')
    vec(368,154,14,8,C);text(375,175,'$C$',8,C)
    # Router is INSIDE the one reused AGE call, rather than an extra module.
    rect(394,142,103,42,tint(C,.055),'#AFCABB',.7)
    text(445,151,'Shared AGE (A)',8.5,bold=True)
    text(449,164,r'$\widetilde B_1=B_1+\beta C$',7.8)
    text(449,177,'Router: C',7.7)
    arrow([(383,158),(389,158),(389,164),(395,164)],C,.85,True,src='C',dst='shared_AGE_basis')
    arrow([(389,158),(389,177),(395,177)],C,.85,True,src='C',dst='shared_AGE_router')
    text(358,191,r'$B_0,B_2,B_3$ unchanged',7.2,G)
    text(420,192,r'$H_m,B^P$',7.7,T)
    arrow([(420,188),(420,184)],T,.85,src='original_Hm_physical_bases',dst='shared_AGE')
    arrow([(485,184),(485,190)],C,.9,src='shared_AGE',dst='new_physical_contribution')
    vec(478,191,14,7,C);text(463,195,r'$D_P^{\rm col}$',7.5,C)
    text(411,208,r'$U_m^{\rm col}=U_m^{\rm pri}+D_{m,P}^{\rm col}-D_{m,P}^{\rm pri}$',8.3)
    line([(324,218),(497,218)],'#D8E5DD',.6)
    text(324,229,'Semantic-guided selective refinement',8.5,bold=True,ha='left')
    # Same-node identity is marked i on both modality nodes.
    text(350,241,r'$U_s^{\rm pri}$',7.5,V)
    rect(326,246,53,20,'white','#D6E0E6',.5,r=1.5,dashed=True)
    dot(336,255,3,V,True);text(336,255,'i',7,INK,True)
    dot(352,255,3,T,False);text(352,255,'i',7,T,True)
    arrow([(339.5,255),(348,255)],C,.85)
    arrow([(355.5,255),(361,255)],C,.85)
    vec(363,251,13,8,T)
    text(418,241,r'$H_s,U_s^{\rm pri};S_s$',7.5,V)
    line([(397,250),(407,247),(409,258)],V,.75)
    for p in [(397,250),(407,247),(409,258)]:
        dot(*p,2,V,True);arrow([p,(421,254)],C,.8)
    dot(424,254,2.5,T)
    arrow([(427,254),(432,254)],C,.85);vec(434,250,13,8,V)
    text(481,254,r'$\varnothing$',16,G)
    text(352,272,'Same-node',7.5);text(418,272,'Semantic neighbor',7.5);text(481,272,'None',7.5)
    # Candidate vectors and selection weights occupy separate inputs of one allocation block.
    rect(324,282,173,22,'white','#D8E5DD',.5)
    text(376,290,'Soft source allocation',7.7)
    arrow([(376,255),(383,255),(383,278),(438,278),(438,294),(440,294)],C,.85,
          src='same_node_candidate',dst='weighted_candidate')
    arrow([(447,254),(453,254),(453,279),(444,279),(444,290)],C,.85,
          src='semantic_candidate',dst='weighted_candidate')
    dot(444,294,4,C);text(444,294,r'$\Sigma$',8.5,C)
    xx=329
    for wt,col in zip(SOURCE,[T,V,NONE]):
        rect(xx,297,88*wt,6,col,'white',.4,0,z=6);xx+=88*wt
    arrow([(418,300),(444,300),(444,298)],C,.8,True,src='source_allocation',dst='weighted_candidate')
    arrow([(481,278),(481,282)],G,.8,True,src='none_option',dst='source_allocation')
    arrow([(448,294),(463,294)],C,.9,src='weighted_candidate',dst='allocated_candidate')
    vec(464,290,15,8,C);text(489,290,r'$c_m$',7.8,C)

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
    (qadir/'layout_audit.json').write_text(json.dumps({'version':'V3.1','outside_canvas':outside,'text_bbox_overlap_candidates':over,'box_text_overflow':boxover,'label_extents':ext},indent=2),encoding='utf-8')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig.savefig(ROOT/'figure2.svg',metadata={'Date':None,'Title':'MRAGE Figure 2 V3.1'})
        fig.savefig(ROOT/'figure2_v3_1.pdf',metadata={'CreationDate':None,'ModDate':None,'Title':'MRAGE Figure 2 V3.1'})
        fig.savefig(ROOT/'figure2.png',dpi=600);fig.savefig(qadir/'figure2_large_preview.png',dpi=200)
    shutil.copyfile(ROOT/'figure2_v3_1.pdf',ROOT/'figure2.pdf')
    im=Image.open(ROOT/'figure2.png');read=im.resize((710,round(im.height*710/im.width)),Image.Resampling.LANCZOS)
    read.save(ROOT/'figure2_reading_size.png');ImageOps.grayscale(read).save(qadir/'figure2_grayscale.png')
    doc=pymupdf.open(ROOT/'figure2.pdf');page=doc[0];page.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False).save(qadir/'figure2_pdf_preview.png')
    for versions,filename in [(['v3','current'],'figure2_v3_v3_1_comparison.png'),(['v3','v4','current'],'figure2_v3_v4_v3_1_comparison.png')]:
        images=[read.convert('RGB') if ver=='current' else Image.open(ROOT/'history'/ver/'figure2_reading_size.png').convert('RGB') for ver in versions]
        cmp=Image.new('RGB',(730*len(images)-20,max(i.height for i in images)+30),'white');d=ImageDraw.Draw(cmp)
        for n,(imc,ver) in enumerate(zip(images,versions)):
            cmp.paste(imc,(730*n,25));d.text((730*n+6,6),'V3.1' if ver=='current' else ver.upper(),fill=INK)
        cmp.save(qadir/filename)
    fonts=[{'basefont':f[3],'embedded':bool(doc.extract_font(f[0])[3])} for f in page.get_fonts(full=True)]
    opacity=[a.get_alpha() for a in ax.patches if a.get_alpha() not in (None,1.0)]
    q={'version':'V3.1','status':'review-ready','width_inches':W/72,'height_inches':H/72,'png_px':list(im.size),'reading_png_px':list(read.size),'png_dpi':list(im.info['dpi']),
       'pdf_page_pt':list(page.rect),'pdf_fonts':fonts,'pdf_raster_image_count':len(page.get_images()),'warnings':[str(w.message) for w in caught],
       'outside_canvas':outside,'box_text_overflow':boxover,'text_bbox_overlap_candidates':over,'nonopaque_scientific_shapes':opacity,
       'canonical_pdf_equal_v3_1':(ROOT/'figure2.pdf').read_bytes()==(ROOT/'figure2_v3_1.pdf').read_bytes(),
       'expert_palette':E,'expert_label_foregrounds':[contrast(c) for c in E],'routing_i':RI,'routing_j':RJ,'source_weights':SOURCE,'all_schematic_values':'illustrative, not measured',
       'final_insertion_approved':False,'python':platform.python_version(),'matplotlib':matplotlib.__version__}
    (qadir/'export_qa.json').write_text(json.dumps(q,indent=2),encoding='utf-8')
    (qadir/'dataflow_audit.json').write_text(json.dumps({'edges':FLOWS,'architecture':'V3_overview_plus_AB','independent_contexts':True,'symmetric_directions':True,'weighted_operation':'all four responses and pi_i enter Sigma_pi separately','none_feature_candidate':False},indent=2),encoding='utf-8')
    log=json.dumps({k:val for k,val in q.items() if k!='pdf_fonts'},indent=2)
    (qadir/'execution_log.txt').write_text(log+'\n',encoding='utf-8')
    print(log)

def main():
    global ax,H
    # First layout is rendered for autonomous inspection before final packing.
    H=338.4
    font=next(n for n in STYLE['font_priority'] if any(f.name==n for f in font_manager.fontManager.ttflist))
    plt.rcParams.update({'font.family':font,'mathtext.fontset':'stix','font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'mrage-figure2-v3-1','figure.facecolor':'white','text.color':INK})
    fig=plt.figure(figsize=(7.1,4.7),dpi=150);ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(H,0));ax.axis('off')
    overview();adaptive();enhancement()
    # The final update carries both actual candidate information and soft control.
    box(327,310,98,14,'Gated & bounded update',7.5,fill=tint(C,.055),edge='#AFCABB')
    arrow([(472,298),(472,307),(411,307),(411,310)],C,.85,src='allocated_candidate',dst='gated_bounded_update')
    arrow([(425,317),(434,317)],C,.95,src='gated_bounded_update',dst='delta')
    rect(435,311.5,16,11,tint(C,.15),C,.6,r=1,z=6);text(443,317,r'$\Delta_m$',7.7,C)
    arrow([(452,317),(458,317)],C,.95,src='delta',dst='residual_addition')
    plus(462,317);arrow([(466,317),(474,317)],C,.95)
    vec(476,313,13,8,C);text(499,317,r'$F_m$',8.2,C)
    text(491,304,r'$U_m^{\rm col}$',7.7,T)
    arrow([(491,310),(491,311),(462,311),(462,313)],T,.85,src='target_Ucol',dst='residual_addition')
    export(fig);plt.close(fig)

if __name__=='__main__':main()
