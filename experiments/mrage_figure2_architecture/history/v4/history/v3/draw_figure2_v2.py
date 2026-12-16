"""MRAGE Figure 2 V2: graphical explanatory architecture; no measured results."""
from pathlib import Path
import shutil
import json, warnings, platform
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import pymupdf
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Rectangle, Polygon, Arc
import vector_primitives as v
ROOT=Path(__file__).resolve().parent
W,H=511.2,302.4
T,V,C,G,INK=v.BLUE,v.ORANGE,v.TEAL,v.LINE,v.INK
t,ln,rect,box,mat,ref=v.text,v.line,v.rect,v.box,v.matrix,v.badge
SOURCE_WEIGHTS=[.35,.50,.15]  # illustrative only

def dot(x,y,r=2.1,col=G,filled=False):
    v.ax.add_patch(Circle((x,y),r,facecolor=col if filled else 'white',edgecolor=col,lw=.8,zorder=5))

def topo(x,y,s=1,col=G,relation=0,target=True,attributes=False):
    pts=np.array([[0,8],[12,0],[26,6],[5,24],[24,26]],float)*s+[x,y]
    edges=[[(0,1),(0,3),(1,2),(1,3),(2,4),(3,4)],[(0,2),(0,3),(1,3),(1,4),(2,3)],[(0,1),(0,4),(1,2),(2,4),(3,4)]][relation]
    for a,b in edges:ln([pts[a],pts[b]],col,.65,arrow=False)
    for i,(xx,yy) in enumerate(pts):
        dot(xx,yy,2*s,col,i==1)
        if attributes:
            ln([(xx-2*s,yy-4*s),(xx,yy-4*s)],T,.9,arrow=False)
            v.ax.add_patch(Rectangle((xx+s,yy-5*s),2*s,2*s,fill=False,edgecolor=V,lw=.5,zorder=4))
    if target:v.ax.add_patch(Circle(pts[1],4*s,fill=False,edgecolor=col,lw=.45,alpha=.5,zorder=3))
    return pts

def vec(x,y,w=17,h=8,col=T):
    v.ax.add_patch(Rectangle((x,y),w,h,facecolor=col,edgecolor=col,lw=.45,alpha=.7,zorder=4))
    for k in range(1,5):ln([(x+w*k/5,y),(x+w*k/5,y+h)],'white',.4,arrow=False,zorder=5)

def op(x,y,symbol='+',r=3.8,col=G):
    dot(x,y,r,col);t(x,y,symbol,9,col)

def paper(x,y):
    rect(x,y,16,11,'#F2F6FA',T,.55,1)
    for k in range(3):ln([(x+3,y+3+k*2.5),(x+12-(k==2)*3,y+3+k*2.5)],T,.6,arrow=False)

def picture(x,y):
    rect(x,y,16,13,'#FCF7F0',V,.55,1)
    v.ax.add_patch(Polygon([[x+5,y+4],[x+11,y+4],[x+10,y+10],[x+6,y+10]],closed=True,facecolor='#EED7B8',edgecolor=V,lw=.65,zorder=4))
    ln([(x+4.5,y+3),(x+11.5,y+3)],V,.7,arrow=False)
    v.ax.add_patch(Arc((x+11,y+6.5),4,4,theta1=-90,theta2=90,edgecolor=V,lw=.65,zorder=4))

def overall():
    for x,label in [(45,'Multimodal graph'),(192,'Adaptive encoding'),(327,'Cross-modal enhancement'),(463,'Fusion / tasks')]:t(x,8,label,9,bold=True)
    pts=topo(12,24,1.12,G,0,attributes=True)
    ln([pts[1]+[4,0],[50,24],[55,24]],G,.5,arrow=False)
    paper(57,18);picture(57,37);t(65,57,'coffee',7,V,role='annotation')
    ln([(74,23),(80,23),(80,31),(88,31)],T,.65)
    ln([(74,44),(80,44),(80,59),(88,59)],V,.65)
    for m,col,cy in [('T',T,31),('V',V,59)]:
        mat(90,cy-5,13,10,col);t(96,cy-13,rf'$X_{m}$',8,col)
        ln([(104,cy),(126,cy)],col,.8)
        v.ax.add_patch(Polygon([[113,cy-3],[118,cy],[113,cy+3]],closed=True,fill=False,edgecolor=col,lw=.65,zorder=4))
        mat(134,cy-5,12,10,col);t(140,cy+11,rf'$H_{m}$',8,col)
        for dy,lab in [(-5,'P'),(5,rf'$S_{m}$')]:
            box(163,cy+dy-4.2,22,8.4,lab,edge='#ADC1D0',size=7.5)
            ln([(148,cy),(154,cy),(154,cy+dy),(163,cy+dy)],col,.7)
            ln([(185,cy+dy),(194,cy+dy),(194,cy),(202,cy)],col,.7)
        ln([(148,cy),(151,cy),(151,cy-13),(207,cy-13),(207,cy-4)],col,.55)
        op(207,cy,'+',3.9);ln([(211,cy),(221,cy)],col)
        vec(223,cy-4,13,8,col);t(230,cy+11,rf'$U_{m}^{{\rm pri}}$',8,col)
        ln([(237,cy),(251,cy)],col)
        rect(252,cy-8,29,16,'#F4F8F5','#C1D6CA',.5,2)
        ref(260,cy,'A',T,3.4);vec(269,cy-3,8,6,C)
        ln([(281,cy),(294,cy)],col)
        vec(296,cy-4,13,8,col);t(303,cy+11,rf'$U_{m}^{{\rm col}}$',8,col)
        ln([(310,cy),(327,cy)],col)
        for xx,yy in [(330,cy-4),(330,cy+4)]:dot(xx,yy,1.4,C,True)
        ln([(332,cy-4),(341,cy),(356.5,cy)],C,.6)
        ln([(332,cy+4),(341,cy)],C,.6,arrow=False)
        t(346,cy-7,r'$\Delta$',7.5,C)
        ln([(313,cy),(316,cy),(316,cy-11),(360,cy-11),(360,cy-3.5)],col,.55)
        op(360,cy,'+',3.5);ln([(364,cy),(373,cy)],col)
        mat(376,cy-5,12,10,col);t(382,cy+11,rf'$F_{m}$',8,col)
        ln([(389,cy),(407,cy),(407,45),(419,45)],col,.8)
    ref(244,8,'A',T,3.8);ref(400,8,'B',C,3.8)
    t(113,69,'Projection',7.2,G,role='annotation')
    v.ax.add_patch(Polygon([[421,37],[430,37],[435,45],[430,53],[421,53],[416,45]],closed=True,facecolor='#F6F7F8',edgecolor=G,lw=.7,zorder=4))
    t(426,45,r'$f$',9);ln([(435,45),(444,45)])
    mat(446,39,13,12,C);t(452,62,r'$Z$',9)
    for cy,lab in [(27,'NC'),(61,'LP')]:
        ln([(460,45),(466,45),(466,cy),(473,cy)],G,.65)
        p=np.array([[475,cy],[482,cy-5],[490,cy+1],[483,cy+7]])
        for a,b in [(0,1),(0,3),(1,2)]:ln([p[a],p[b]],G,.55,arrow=False)
        for j,(x,y) in enumerate(p):dot(x,y,1.7,[T,V,C,G][j] if lab=='NC' else G,lab=='NC')
        if lab=='LP':ln([p[2],p[3]],C,.9,dashed=True,arrow=False)
        t(503,cy+1,lab,7.5,bold=True)
    ln([(5,77),(506,77)],'#D7DFE5',.65,arrow=False)

def core():
    rect(5,82,321,210,'#FAFCFD',edge='#D9E4ED',lw=.55,radius=2)
    t(13,91,'A  Modality–relation adaptive graph experts',10,bold=True,ha='left')
    for x,label,size in [(46,'Multi-order bases',8.5),(156,'Shared expert bank',9),(278,'Adaptive response',8.5)]:t(x,108,label,size,bold=True)
    pts=topo(17,121,1.18,G,0)
    for rad in [7.5,12,17]:v.ax.add_patch(Circle(pts[1],rad,fill=False,edgecolor=T,alpha=.14,lw=.6,zorder=0))
    t(65,128,'$P$',8.5);t(64,141,'Observed',7.2,G,role='annotation')
    for k in range(4):mat(12+k*18,162,11,10,T);t(17.5+k*18,180,rf'$B_{k}$',8)
    topo(16,192,.78,T,1);topo(53,192,.78,V,2)
    t(27,220,r'$S_T$',8,T);t(64,220,r'$S_V$',8,V);t(46,231,'Feature KNN',7.5,G)
    for x,k in [(28,0),(57,1)]:mat(x-5,243,11,10,T);t(x,263,rf'$B_{k}$',8)
    ln([(85,166),(93,166)],G,.8)
    ln([(82,248),(89,248),(89,196),(93,196)],G,.8)
    rect(94,117,124,106,'white',edge='#ABC2D4',lw=.8,radius=2,dashed=True)
    a=v.THETA/(np.abs(v.THETA).sum(1,keepdims=True)+1e-8)
    for e,(cy,col) in enumerate(zip([132,157,182,207],v.EXPERT)):
        dot(106,cy,7,col,True);t(106,cy,f'E{e+1}',8,INK,bold=True)
        ln([(120,cy),(166,cy)],G,.5,arrow=False,zorder=5)
        for k,value in enumerate(a[e]):v.ax.add_patch(Rectangle((123+k*10,cy if value<0 else cy-value*22),6.5,abs(value)*22,facecolor=col,edgecolor=G if e==0 else col,lw=.25,zorder=4))
        ln([(168,cy),(185,cy)],col,.75);vec(188,cy-4.5,22,9,col)
        ln([(211,cy),(232,cy)],col,.9);op(237,cy,r'$\times$',4.3,col)
        ln([(241.3,cy),(278,169)],col,1.05 if e in [1,3] else .45)
    t(156,230,'Residual transform',7.5,G)
    op(285,169,r'$\Sigma$',7,G);ln([(292,169),(304,169)],G,.9)
    mat(307,163,12,12,C);t(313,189,r'$R_i$',9,C)
    for k in range(4):t(126+k*10,216,str(k),6.8,G,role='annotation')
    topo(100,247,.40,G,0,False);t(124,246,'T / P',7.5)
    vec(118,256,12,6,C);t(138,259,'$C$',8,C);ln([(143,252),(151,252)],G,.75)
    box(153,240,61,24,'Node-wise Router\nTop-2',fill='#EDF3F7',edge='#A9C0D1',size=8,bold=True)
    for cy,node,weights in [(245,'$i$',[0,.6,0,.4]),(261,'$j$',[.35,0,.65,0])]:
        ln([(214,252),(218,252),(218,cy),(230,cy)],G,.6);t(225,cy-5,node,7.5)
        xx=233
        for e,(wt,col) in enumerate(zip(weights,v.EXPERT)):
            if wt:
                v.ax.add_patch(Rectangle((xx,cy-4.5),wt*69,9,facecolor=col,edgecolor='white',lw=.45,zorder=4))
                t(xx+wt*69/2,cy,f'E{e+1}',7,INK,role='annotation');xx+=wt*69
    ln([(303,245),(322,245),(322,119),(285,119),(285,161.8)],C,.7,dashed=True)
    t(295,128,r'$\pi_i$',8,C)
    t(13,282,'Solid: representations   Dashed: conditions / weights',7.2,G,ha='left',role='annotation')

def enhancement():
    rect(335,82,171,210,'#FBFDFC',edge='#D9E7DE',lw=.55,radius=2)
    t(342,91,'B  Cross-modal context enhancement',9,bold=True,ha='left')
    t(342,105,'Topology-guided collaboration',8,bold=True,ha='left')
    topo(346,118,.91,V,0);t(358,151,r'$H_s\ ;P$',8,V)
    ln([(374,130),(383,130)],C,.8);vec(385,124,14,12,C);t(392,150,'$C$',8.5,C)
    t(453,120,r'$\widetilde B_1=B_1+\beta C$',8.3)
    box(427,138,43,13,'Router',edge='#BCD2C4',size=7.5)
    ln([(400,130),(409,130),(409,120),(417,120)],C,.7,dashed=True)
    ln([(409,130),(409,144.5),(427,144.5)],C,.7,dashed=True)
    ln([(453,125),(453,130),(480,130),(482,132)],C,.6)
    ln([(470,144.5),(486,144.5),(486,141)],C,.6);ref(486,135,'A',T,5.2)
    t(486,156,r'$H_m$',8,T);ln([(482,153),(479,153),(479,135),(480.5,135)],T,.55)
    for cy,stage in [(168,'pri'),(188,'col')]:
        for xx,lab,col in [(350,'H',T),(383,'P',G if stage=='pri' else C),(416,'S',T)]:vec(xx,cy-4,11,8,col)
        t(371,cy,'+',8);t(403,cy,'+',8);ln([(429,cy),(444,cy)],G,.65)
        t(463,cy,rf'$U_m^{{\rm {stage}}}$',8)
    t(356,159,'$H$',7.5);t(389,159,r'$D_P^{\rm pri}$',7.5);t(422,159,r'$D_S$',7.5)
    t(389,198,r'$D_P^{\rm col}$',7.5,C)
    ln([(486,140.5),(501,140.5),(501,178),(392,178),(392,188)],C,.75)
    ln([(342,202),(499,202)],'#D5E4DA',.5,arrow=False)
    t(342,211,'Semantic-guided selective refinement',8,bold=True,ha='left')
    t(359,223,r'$U_s^{\rm pri}$',7.5,V);t(426,223,r'$H_s,U_s^{\rm pri};S_s$',7.5,V)
    dot(350,237,3,V,True);dot(370,237,3,T,False);ln([(353,237),(366,237)],C,.8)
    t(389,237,r'$U_m^{\rm col}$',7.5,T)
    for xy in [(407,234),(416,231),(419,240)]:dot(*xy,2,V,True);ln([xy,(434,237)],C,.65)
    dot(438,237,3,T);t(483,236,r'$\varnothing$',16,G)
    t(360,250,'Same-node',7.5);t(426,250,'Semantic neighbor',7.5);t(484,250,'None',7.5)
    for xx in [360,426,483]:ln([(xx,254),(xx,258),(426,258)],C,.5,arrow=False)
    ln([(426,258),(426,260)],C,.5)
    t(349,264,'Soft',7.5,G);xx=365
    for wt,col in zip(SOURCE_WEIGHTS,[T,V,'#B2B7BD']):
        v.ax.add_patch(Rectangle((xx,260),wt*128,7,facecolor=col,edgecolor='white',lw=.4,zorder=4));xx+=wt*128
    ln([(426,267),(426,270)],C,.6)
    box(345,271,124,13,'Gated & bounded update',edge='#ACCAB7',size=7.5)
    ln([(469,277.5),(478,277.5)],C,.8);op(482,277.5,'+',3.7)
    ln([(486,277.5),(496,277.5)],C,.7);t(503,277.5,r'$F_m$',8,C)
    t(473,269,r'$\Delta$',7.5,C);t(482,288,r'$U_m^{\rm col}$',7.5,T)
    ln([(482,284),(482,281.3)],T,.6)

def main():
    v.H=H
    font=next(n for n in v.STYLE['font_priority'] if any(f.name==n for f in font_manager.fontManager.ttflist))
    plt.rcParams.update({'font.family':font,'mathtext.fontset':'stix','font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'mrage-figure2-v2','figure.facecolor':'white','text.color':INK})
    fig=plt.figure(figsize=(7.1,4.2),dpi=150);v.ax=fig.add_axes([0,0,1,1]);v.ax.set(xlim=(0,W),ylim=(H,0));v.ax.axis('off')
    overall();core();enhancement()
    t(5,297,'Graph / feature glyphs and weights are illustrative.',7,G,ha='left',role='annotation')
    t(505,297,r'$m$: target; $s$: other modality.  A: reused operator.',7,G,ha='right',role='annotation')
    audit=v.qa(fig)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig.savefig(ROOT/'figure2.svg',metadata={'Date':None,'Title':'MRAGE Figure 2 V2 — visual architecture'})
        fig.savefig(ROOT/'figure2_v2.pdf',metadata={'CreationDate':None,'ModDate':None,'Title':'MRAGE Figure 2 V2'})
        fig.savefig(ROOT/'figure2.png',dpi=600);fig.savefig(ROOT/'qa/figure2_large_preview.png',dpi=200)
    im=Image.open(ROOT/'figure2.png');reading=im.resize((710,420),Image.Resampling.LANCZOS);reading.save(ROOT/'figure2_reading_size.png')
    ImageOps.grayscale(reading).save(ROOT/'qa/figure2_grayscale.png')
    doc=pymupdf.open(ROOT/'figure2_v2.pdf');page=doc[0];page.get_pixmap(matrix=pymupdf.Matrix(2.2,2.2),alpha=False).save(ROOT/'qa/figure2_pdf_preview.png')
    prev=Image.open(ROOT/'history/v1/figure2_reading_size.png').convert('RGB')
    comp=Image.new('RGB',(710,prev.height+reading.height+44),'white');comp.paste(prev,(0,18));comp.paste(reading.convert('RGB'),(0,prev.height+42))
    draw=ImageDraw.Draw(comp);draw.text((8,2),'V1 — text-centered',fill=INK);draw.text((8,prev.height+25),'V2 — graphic architecture',fill=INK)
    comp.save(ROOT/'qa/figure2_v1_v2_comparison.png')
    fontchecks=[{'basefont':f[3],'embedded':bool(doc.extract_font(f[0])[3])} for f in page.get_fonts(full=True)]
    q={'version':'V2','executed_local':True,'python':platform.python_version(),'matplotlib':v.matplotlib.__version__,'actual_font':font,'width_inches':7.1,'height_inches':4.2,'png_px':list(im.size),'png_dpi':list(im.info['dpi']),'reading_png_px':list(reading.size),'pdf_page_pt':list(page.rect),'pdf_raster_image_count':len(page.get_images()),'pdf_fonts':fontchecks,'warnings':[str(x.message) for x in caught],'outside_canvas':audit['outside_canvas'],'text_bbox_overlap_candidates':audit['text_bbox_overlap_candidates'],'box_text_overflow':audit['box_text_overflow'],'expert_palette':v.EXPERT,'routing_i':[0,.6,0,.4],'routing_j':[.35,0,.65,0],'source_weights':SOURCE_WEIGHTS,'coefficient_profile':'Actual physical L1-normalized initialization, illustrative','all_weights':'illustrative, not measured','final_insertion_approved':False,'status':'review-ready','panel_widths_pt':{'A':321,'B':171}}
    doc.close()
    try:
        shutil.copyfile(ROOT/'figure2_v2.pdf',ROOT/'figure2.pdf')
        q['canonical_pdf_updated']=True
    except PermissionError:
        q['canonical_pdf_updated']=False
    (ROOT/'qa/export_qa.json').write_text(json.dumps(q,indent=2),encoding='utf-8');print(json.dumps({k:val for k,val in q.items() if k!='pdf_fonts'},indent=2));plt.close(fig)

if __name__=='__main__':main()
