#!/usr/bin/env python3
"""MRAGE Figure 2 V1: reproducible, editable explanatory vector diagram.

Run: python experiments/mrage_figure2_architecture/draw_figure2.py
No model execution, measured results, generated images, or external requests.
"""
from pathlib import Path
import hashlib
import json
import platform
import warnings
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image, ImageOps
import pymupdf

ROOT = Path(__file__).resolve().parent
W, H = 511.2, 302.4
TEXTS = []
BOXES = []


def source_constants():
    """Read audited Figure 2-only constants; full model/style scripts are not shipped."""
    style=json.loads((ROOT/'sources/formal_style.json').read_text(encoding='utf-8'))
    model=json.loads((ROOT/'sources/model_figure_constants.json').read_text(encoding='utf-8'))
    return style['palette'],np.array(model['initial_theta'])


P, THETA = source_constants()
INK, LINE = P['text'], '#748493'
BLUE, ORANGE, TEAL, GRAY = (P[k] for k in ('blue', 'orange', 'teal', 'slate'))
STYLE=json.loads((ROOT/'sources/formal_style.json').read_text(encoding='utf-8'))
EXPERT = STYLE['expert_colors']  # exact EXPERT_COLORS, formal Figure 3(b)/4(a)
BG_A, BG_B = '#F2F6F9', '#F0F6F3'


def text(x, y, label, size=7.5, color=INK, ha='center', bold=False, role='label', **kw):
    obj = ax.text(x, y, label, fontsize=size, color=color, ha=ha, va='center',
                  fontweight='bold' if bold else 'normal', zorder=8, **kw)
    obj.set_gid('text-%03d'%len(TEXTS))
    TEXTS.append((obj, role))
    return obj


def rect(x, y, w, h, fill='white', edge='#C2CDD5', lw=.65, radius=2, dashed=False):
    p = FancyBboxPatch((x,y), w,h,boxstyle=f'round,pad=0,rounding_size={radius}',
                       facecolor=fill,edgecolor=edge,linewidth=lw,
                       linestyle=(0,(2,2)) if dashed else '-',zorder=1)
    ax.add_patch(p)
    return p


def box(x,y,w,h,label,fill='white',edge='#B7C6CF',size=7.5,color=INK,bold=False):
    rect(x,y,w,h,fill,edge)
    t = text(x+w/2,y+h/2,label,size,color,bold=bold)
    BOXES.append((t,(x,y,w,h)))


def line(points,color=LINE,lw=.7,dashed=False,arrow=True,zorder=3):
    points=np.asarray(points,float)
    if len(points)>2:
        ax.plot(points[:-1,0],points[:-1,1],color=color,lw=lw,
                linestyle=(0,(2,1.5)) if dashed else '-',zorder=zorder,
                solid_capstyle='round')
    if arrow:
        ax.add_patch(FancyArrowPatch(tuple(points[-2]),tuple(points[-1]),arrowstyle='-|>',
                                    mutation_scale=5.1,color=color,linewidth=lw,
                                    linestyle=(0,(2,1.5)) if dashed else '-',
                                    shrinkA=0,shrinkB=0,zorder=zorder))
    else:
        ax.plot(points[:,0],points[:,1],color=color,lw=lw,
                linestyle=(0,(2,1.5)) if dashed else '-',zorder=zorder)


def badge(x,y,label,color=LINE,r=4.5):
    ax.add_patch(Circle((x,y),r,facecolor='white',edgecolor=color,linewidth=.75,zorder=6))
    text(x,y,label,7.1,color,bold=True,role='reference')


def graph(x,y,color,relation=0,scale=1):
    points=np.array([[0,4],[10,0],[21,5],[5,16],[18,17]])*scale+[x,y]
    edges=[[(0,1),(0,3),(1,2),(1,3),(2,4),(3,4)],
           [(0,2),(0,3),(1,3),(1,4),(2,3)],
           [(0,1),(0,4),(1,2),(2,4),(3,4)]][relation]
    for i,j in edges:
        line([points[i],points[j]],color,.7,arrow=False)
    for i,pt in enumerate(points):
        ax.add_patch(Circle(pt,1.5*scale,facecolor=color if i==1 else 'white',
                            edgecolor=color,lw=.65,zorder=4))


def matrix(x,y,w,h,color):
    ax.add_patch(Rectangle((x+1.3,y-1.3),w,h,facecolor='white',edgecolor=color,lw=.4,zorder=3))
    ax.add_patch(Rectangle((x,y),w,h,facecolor=color,alpha=.60,edgecolor=color,lw=.4,zorder=4))
    for j in range(1,4):line([(x+j*w/4,y),(x+j*w/4,y+h)],'white',.35,arrow=False,zorder=5)
    line([(x,y+h/2),(x+w,y+h/2)],'white',.35,arrow=False,zorder=5)


def upper():
    # Top-level state paths. All detail references are circles; data arrows are solid.
    text(6,7,'MRAGE',10.5,bold=True,ha='left')
    text(505,7,'Text / visual states on the same node set',7.5,LINE,ha='right')
    rect(5,18,84,85,'#F7F8FA',edge='#DAE0E5',lw=.5,radius=3)
    rect(112,18,143,85,BG_A,edge='#D8E3EB',lw=.5,radius=3)
    rect(266,18,192,85,BG_B,edge='#D2E2D9',lw=.5,radius=3)
    text(47,25,'Input graph',8.5,bold=True)
    text(183,25,'Private encoding',8.5,bold=True)
    badge(246,25,'A',BLUE)
    text(361,25,'Cross-modal context enhancement',8.5,bold=True)
    badge(450,25,'B',TEAL)
    # Fixed graphs: identical node locations, different edges.
    for xx,col,rel,lab in [(13,LINE,0,'$P$'),(39,BLUE,1,'$S_T$'),(65,ORANGE,2,'$S_V$')]:
        graph(xx,33,col,rel,.76)
        text(xx+8,51,lab,7.5)
    text(47,60,'Fixed raw-feature KNN',7.5,LINE)
    for m,src,col,cy in [('T','V',BLUE,73),('V','T',ORANGE,93)]:
        text(18,cy,'Text' if m=='T' else 'Visual',7.5,col,ha='left',bold=True)
        matrix(42,cy-4,9,8,col)
        text(57,cy,rf'$X_{m}$',8,col)
        line([(63,cy),(87,cy)],col)
        text(72,cy-8,'proj.',6.5,LINE,role='annotation')
        text(96,cy,rf'$H_{m}$',8.5,col)
        # Parallel P / S calls: one fork, two independent branches, one merge.
        for dy,rel in [(-5,'P'),(5,rf'S_{m}')]:
            box(125,cy+dy-4.4,47,8.8,rf'AGE$({rel},0)$',size=7.5)
            line([(105,cy),(118,cy),(118,cy+dy),(125,cy+dy)],col,.65)
            line([(172,cy+dy),(178,cy+dy),(178,cy),(183,cy)],col,.65)
        box(184,cy-8.3,39,16.6,'Relation mix\n'+r'$+\ H$',size=7.5)
        line([(223,cy),(232,cy)],col)
        text(243,cy,rf'$U^{{\rm pri}}_{m}$',8.5,col)
        # B encompasses two operations, both subordinate to one title.
        line([(254,cy),(271,cy)],col)
        box(272,cy-8.3,57,16.6,'Physical\nupdate',edge='#A8C5B8',size=7.5)
        badge(323,cy-6.9,'A',BLUE,r=3.3)
        line([(329,cy),(335,cy)],col)
        text(348,cy,rf'$U^{{\rm col}}_{m}$',8.2,col)
        line([(361,cy),(370,cy)],col)
        box(371,cy-8.3,58,16.6,'Semantic\nrefinement',edge='#A8C5B8',size=7.5)
        line([(429,cy),(437,cy)],col)
        text(448,cy,rf'$F_{m}$',8.5,col)
        line([(456,cy),(465,cy),(465,83),(473,83)],col)
    # Sources named rather than long cross-lane arrows.
    text(302,43,r'from $H_s,P$',7.5,TEAL)
    text(400,43,r'from $H_s,U_s^{\rm pri},S_s$',7.5,TEAL)
    text(183,43,r'$P\parallel S_m$; independent calls',7.5,LINE)
    text(183,54,'Independent sigmoid strengths',7.5,LINE)
    box(474,66,32,33,'Fusion\n$Z$\nNC / LP',fill='#F7F8FA',size=7.5,bold=True)


def panel_a():
    rect(5,114,306,180,BG_A,edge='#B9CDDC',lw=.75,radius=3)
    text(14,124,'A  Modality–relation adaptive graph experts',9.5,bold=True,ha='left')
    text(14,136,'One operator, shared across modalities, relations and stages',7.5,LINE,ha='left')
    text(46,150,'Relation bases',8,bold=True)
    text(151,150,'One shared bank',8,bold=True)
    text(265,150,'Weighted sum',8,bold=True)
    # One input relation is used per call, never P followed by S.
    graph(16,162,LINE,0,.85)
    text(55,164,'Physical',7.5,bold=True)
    text(57,175,r'$P:\ B_0$–$B_3$',7.5)
    for k in range(4):
        matrix(15+k*16.5,186,11,7,BLUE)
        text(20.5+k*16.5,200,rf'$B_{k}$',7.5)
    graph(16,211,BLUE,1,.8)
    text(57,212,'Semantic',7.5,bold=True)
    text(57,223,r'$S_m:\ B_0,B_1$',7.5)
    text(46,236,r'$B_0={\rm LN}(H_m)$',7.5,LINE)
    line([(83,186),(91,186)],LINE)
    line([(83,222),(88,222),(88,205),(91,205)],LINE)
    # Exactly one shared pool. Profiles are actual initialization, not fitted results.
    rect(92,158,116,74,'white',edge='#9DB8CB',lw=.7,dashed=True)
    a=THETA/(np.abs(THETA).sum(1,keepdims=True)+1e-8)
    ys=[167,185,203,221]
    for e,(cy,col) in enumerate(zip(ys,EXPERT)):
        rect(96,cy-7,108,14,'#FFFFFF',edge=col,lw=.75,radius=1.4)
        rect(96,cy-7,16,14,col,edge=col,lw=0,radius=1.4)
        text(104,cy,f'E{e+1}',7.5,INK,bold=True)
        # Zero reference remains visible through bars of either sign.
        line([(117,cy),(149,cy)],'#7C8995',.45,arrow=False,zorder=5)
        for k,v in enumerate(a[e]):
            xx=119+k*7.2
            ax.add_patch(Rectangle((xx,cy if v<0 else cy-v*9),4.4,abs(v)*9,
                                  facecolor=col,edgecolor='none',zorder=4))
        text(178,cy,'Res. MLP + LN',7.5)
        line([(150,cy),(153,cy)],LINE,.5)
        # All expert outputs feed the combination, including zero-weight terms.
        line([(204,cy),(216,cy)],col,.8)
        ax.add_patch(Circle((221,cy),4.1,facecolor='white',edgecolor=col,lw=.7,zorder=4))
        text(221,cy,r'$\times$',8,col)
        text(233,cy-5.7,['0','.6','0','.4'][e],7.0,INK,role='annotation')
        line([(225.1,cy),(264,194)],col,.8 if e in (1,3) else .45)
    ax.add_patch(Circle((270,194),7,facecolor='white',edgecolor=LINE,lw=.8,zorder=5))
    text(270,194,r'$\Sigma$',12)
    line([(277,194),(288,194)])
    matrix(291,189,10,10,BLUE)
    text(296,210,r'$R_i$',8.5,bold=True)
    text(260,226,'All 4 computed',7.5,LINE)
    text(150,240,'Truncate orders, then normalize by '+r'$\sum|\theta|$',7.5,LINE)
    # Parallel router path; a dashed arrow indicates a weight, not feature flow.
    line([(14,246),(302,246)],'#CEDAE4',.5,arrow=False)
    text(14,257,r'$H_i,B_{1,i},B_{1,i}-H_i$',7.5,ha='left')
    text(14,270,r'$e_m,e_r,C_i$',7.5,ha='left')
    line([(103,264),(113,264)])
    box(114,254,40,21,'Shared\nRouter',fill='#DFEAF2',size=7.5,bold=True)
    line([(154,264),(163,264)])
    text(183,257,'Top-2',7.5,bold=True)
    text(183,270,'softmax',7.5)
    line([(202,264),(215,264)])
    for cy,label,weights in [(256,'$i$',[0,.6,0,.4]),(272,'$j$',[.35,0,.65,0])]:
        text(220,cy,label,7.5)
        xx=229
        for e,(weight,col) in enumerate(zip(weights,EXPERT)):
            if weight:
                ax.add_patch(Rectangle((xx,cy-4),weight*67,8,facecolor=col,edgecolor='white',lw=.35,zorder=4))
                text(xx+weight*67/2,cy,f'E{e+1}',6.7,INK,role='annotation')
                xx+=weight*67
    # Weight vector conditions the combination region, rather than selecting an expert.
    line([(298,256),(306,256),(306,157),(255,157)],TEAL,.7,dashed=True)
    text(249,158,r'$\pi_i$',7.5,TEAL)
    text(14,286,r'$C=0$ private; $C\ne0$ collaborative',7.5,ha='left',color=LINE)
    text(302,286,'Profiles / weights: illustrative',7.1,LINE,ha='right',role='annotation')


def panel_b():
    # One background and one separator: two operations belong to B.
    rect(320,114,186,180,BG_B,edge='#B2CDBF',lw=.75,radius=3)
    text(328,124,'B  Cross-modal context enhancement',9.0,bold=True,ha='left')
    text(328,139,'Topology-guided collaboration',8,bold=True,ha='left')
    for x,w,label in [(328,24,r'$H_s$'),(358,34,'Project'),(398,31,'P agg.'),(435,39,'RMS align')]:
        box(x,147,w,14,label,edge='#B1CABB',size=7.5)
    for a,b in [(352,358),(392,398),(429,435)]:line([(a,154),(b,154)],TEAL)
    line([(474,154),(482,154)],TEAL)
    text(492,154,r'$C$',8.5,TEAL,bold=True)
    # Dual injection is conditioning; the unmodified higher-order bases remain.
    line([(490,161),(490,166),(363,166),(363,170)],TEAL,.65,dashed=True)
    line([(490,166),(455,166),(455,170)],TEAL,.65,dashed=True)
    text(363,176,r'$\widetilde B_1=B_1+\beta C$',8.0)
    text(455,176,r'Router $\leftarrow C$',7.5)
    text(328,189,r'$B_{0,2,3}$ fixed',7.5,LINE,ha='left')
    line([(363,181),(385,181),(385,188),(405,188)],TEAL,.55)
    line([(455,181),(455,183),(415,183),(415,188)],TEAL,.55)
    badge(410,188,'A',BLUE,r=3.7)
    text(424,191,'shared AGE',7.5,LINE,ha='left')
    line([(410,192),(410,194)],TEAL,.55)
    text(413,199,r'$U_m^{\rm col}=U_m^{\rm pri}+D_{m,P}^{\rm col}-D_{m,P}^{\rm pri}$',8.0)
    line([(328,208),(498,208)],'#C7DCCF',.5,arrow=False)
    text(328,218,'Semantic-guided selective refinement',8,bold=True,ha='left')
    text(328,228,r'Target: $U_m^{\rm col}$  (query / residual)',7.5,ha='left')
    text(328,238,r'Source: $U_s^{\rm pri}$  (key / same-node)',7.5,ha='left')
    text(328,248,r'Value: $\phi(0.7H_s+0.3U_s^{\rm pri})$; $S_s$',7.5,ha='left')
    box(328,256,49,13,'Same-node',edge=BLUE,size=7.5)
    box(382,256,66,13,'Semantic nbr.',edge=ORANGE,size=7.5)
    box(453,256,45,13,'None',edge='#ACB5BE',size=7.5)
    for x in [352,415,475]:line([(x,269),(x,272),(413,272),(413,273)],TEAL,.5)
    text(413,277,'Soft weights → accept × gate → bound',7.5)
    line([(413,281),(413,283)],TEAL,.5)
    text(413,288,r'$F_m=U_m^{\rm col}+\Delta_m$',8.0)


def qa(fig):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    inv=ax.transData.inverted()
    extents=[]
    outside=[]
    for obj,role in TEXTS:
        if not obj.get_text():continue
        bb=obj.get_window_extent(renderer)
        xy=inv.transform([[bb.x0,bb.y0],[bb.x1,bb.y1]])
        x0,x1=sorted(xy[:,0]);y0,y1=sorted(xy[:,1])
        extents.append({'text':obj.get_text(),'role':role,'fontsize_pt':obj.get_fontsize(),
                        'bbox_pt':[float(v) for v in [x0,y0,x1,y1]]})
        if x0<0 or y0<0 or x1>W or y1>H:outside.append(obj.get_text())
    box_overflow=[]
    for obj,(x,y,w,h) in BOXES:
        bb=obj.get_window_extent(renderer)
        xy=inv.transform([[bb.x0,bb.y0],[bb.x1,bb.y1]])
        if min(xy[:,0])<x-.1 or max(xy[:,0])>x+w+.1 or min(xy[:,1])<y-.7 or max(xy[:,1])>y+h+.7:
            box_overflow.append(obj.get_text())
    # Flag pairs with appreciable overlapping text bboxes (manual audit still required).
    overlaps=[]
    for i,a in enumerate(extents):
        for b in extents[i+1:]:
            aa=a['bbox_pt'];bb=b['bbox_pt']
            ix=min(aa[2],bb[2])-max(aa[0],bb[0]);iy=min(aa[3],bb[3])-max(aa[1],bb[1])
            if ix>.9 and iy>1.5:overlaps.append([a['text'],b['text'],round(ix*iy,2)])
    report={'figure_inches':[W/72,H/72],'main_label_target_pt':[7.5,9],
            'font':plt.rcParams['font.family'],'outside_canvas':outside,
            'box_text_overflow':box_overflow,'text_bbox_overlap_candidates':overlaps,
            'text_count':len(extents),'label_extents':extents}
    (ROOT/'qa').mkdir(exist_ok=True)
    (ROOT/'qa/layout_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    global ax
    font=next(name for name in STYLE['font_priority']
              if any(f.name==name for f in font_manager.fontManager.ttflist))
    plt.rcParams.update({'font.family':font,'mathtext.fontset':STYLE['math_fontset'],'font.size':7.5,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                         'svg.hashsalt':'mrage-figure2-v1','figure.facecolor':'white',
                         'text.color':INK,'savefig.facecolor':'white'})
    fig=plt.figure(figsize=(7.1,4.2),dpi=150)
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(H,0));ax.axis('off')
    upper();panel_a();panel_b()
    text(6,298,r'$m$: target; $s$: opposite modality.  A: shared operator reference.',6.7,LINE,ha='left',role='annotation')
    text(505,298,'Solid: state flow   Dashed: conditioning / weights',6.7,LINE,ha='right',role='annotation')
    audit=qa(fig)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig.savefig(ROOT/'figure2.svg',metadata={'Date':None,'Title':'MRAGE Figure 2 — explanatory architecture'})
        fig.savefig(ROOT/'figure2.pdf',metadata={'CreationDate':None,'ModDate':None,'Title':'MRAGE architecture'})
        fig.savefig(ROOT/'figure2.png',dpi=600)
        fig.savefig(ROOT/'qa/figure2_large_preview.png',dpi=180)
    im=Image.open(ROOT/'figure2.png')
    reading=im.resize((710,420),Image.Resampling.LANCZOS)
    reading.save(ROOT/'figure2_reading_size.png')
    ImageOps.grayscale(reading).save(ROOT/'qa/figure2_grayscale.png')
    doc=pymupdf.open(ROOT/'figure2.pdf');page=doc[0]
    page.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False).save(ROOT/'qa/figure2_pdf_preview.png')
    fonts=page.get_fonts(full=True)
    font_checks=[{'xref':f[0],'type':f[2],'basefont':f[3],
                 'embedded':len(doc.extract_font(f[0])[3])>0} for f in fonts]
    svg=ET.parse(ROOT/'figure2.svg')
    summary={'executed_local':True,'python':platform.python_version(),'matplotlib':matplotlib.__version__,
             'actual_font':font,'width_inches':W/72,'height_inches':H/72,
             'png_px':list(im.size),'png_dpi':list(im.info.get('dpi',[])),
             'reading_png_px':[710,420],'pdf_page_pt':list(page.rect),
             'pdf_raster_image_count':len(page.get_images()),'pdf_fonts':font_checks,
             'svg_text_count':len(list(svg.iter('{http://www.w3.org/2000/svg}text'))),
             'svg_image_count':len(list(svg.iter('{http://www.w3.org/2000/svg}image'))),
             'warnings':[str(w.message) for w in caught],
             'outside_canvas':audit['outside_canvas'],'box_text_overflow':audit['box_text_overflow'],
             'text_bbox_overlap_candidates':audit['text_bbox_overlap_candidates'],
             'expert_palette':EXPERT,'coefficient_profile':'Physical L1-normalized actual initialization; illustrative',
             'routing_i':[0,.6,0,.4],'routing_j':[.35,0,.65,0],
             'routing_status':'illustrative, same context; not measured',
             'final_insertion_approved':False}
    (ROOT/'qa/export_qa.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='pdf_fonts'},indent=2))
    plt.close(fig)


if __name__=='__main__':main()
