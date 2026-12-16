#!/usr/bin/env python3
"""MRAGE Figure 2 V2 vector primitives: reproducible, editable explanatory vector diagram.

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
W, H = 511.2, 288.0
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


