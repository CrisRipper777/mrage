"""MRAGE Figure 2 V4: one integrated architecture, with V3 opaque glyphs.
The generic (m,r) and target/source mechanisms are independently applied,
not modality feature fusion. Only the final Modality fusion combines T/V.
"""
from pathlib import Path
import json, warnings, platform, shutil
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import pymupdf
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Polygon
import draw_figure2_v3 as v

ROOT=Path(__file__).resolve().parent
W,H=511.2,302.4
T,V,C,G,INK=v.T,v.V,v.C,v.G,v.INK
t,ln,arr,rect,box,vec,mat,graph,dot,plus=v.text,v.line,v.arrow,v.rect,v.box,v.vec,v.matrix,v.graph,v.dot,v.plus


def input_projection():
    t(33,16,'Multimodal\ngraph',9,bold=True)
    graph(13,49,1.05,G,0,True);t(47,83,'$P$',8,G)
    rect(11,101,21,12,v.tint(T,.10),T,.6)
    for k in range(3):ln([(14,104+2.6*k),(28-k,104+2.6*k)],T,.65)
    rect(37,100,18,17,v.tint(V,.10),V,.6)
    v.ax.add_patch(Polygon([[42,105],[50,105],[49,113],[43,113]],closed=True,
        facecolor=v.tint(V,.30),edgecolor=V,lw=.65,zorder=6))
    ln([(41,104),(51,104)],V,.7);t(46,125,'coffee',7.5,V)
    t(33,138,'Pre-extracted\nfeatures',7.5,G)
    t(32,153,'Projection',7.7)
    for m,col,cy in [('T',T,166),('V',V,197)]:
        arr([(13,cy),(23,cy)],col,.9)
        v.ax.add_patch(Polygon([[24,cy-7],[38,cy-5],[38,cy+5],[24,cy+7]],closed=True,
            facecolor=v.tint(col,.15),edgecolor=col,lw=.75,zorder=6))
        arr([(39,cy),(44,cy)],col,.9)
        mat(46,cy-5,11,10,col);t(51.5,cy+14,rf'$H_{m}$',8,col)
        arr([(59,cy),(66.5,cy)],col,1,src=f'H_{m}',dst=f'A_input_{m}')
        dot(69,cy,1.8,col,True)
    t(32,237,'Text',7.5,T);t(32,250,'Visual',7.5,V)
    t(32,284,'Schematic\nattributes',7.0,G,role='annotation')


def adaptive():
    rect(69,4,223,294,'#FCFDFE',v.PALE,.6)
    t(181,16,'A  Modality–relation\nadaptive graph experts',9.5,bold=True)
    t(181,35,'Per modality–relation context',7.7,G)
    t(96,52,'Propagation\nbases',8.3,bold=True)
    graph(83,70,.7,G,0);t(111,79,'$P$',8)
    t(96,101,'Observed\ntopology',7.5)
    for k in range(4):
        mat(75+k*11,119,8,6,T);t(79+k*11,136,rf'$B_{k}$',7.3)
    t(97,154,'Feature KNN',7.5)
    graph(80,165,.5,T,1);graph(105,165,.5,V,2)
    t(87,189,r'$S_T$',7.7,T);t(112,189,r'$S_V$',7.7,V)
    for xx,k in [(85,0),(108,1)]:mat(xx-5,200,10,7,T);t(xx,218,rf'$B_{k}$',7.7)
    # One current basis per invocation, not a P/S merge or fixed expert subset.
    mat(88,229,14,8,T);t(95,249,r'$B^{m,r}$',8)
    arr([(104,233),(122,233)],G,.9,src='one_current_basis',dst='expert_bus')
    ln([(122,87),(122,233)],G,.8,z=5)
    t(182,50,'Shared expert bank',8.7,bold=True)
    t(167,67,'Filter\ncoefficients',7.5);t(219,67,'Expert\nresponses',7.5)
    rect(128,79,108,111,'white','#A6BDCE',.75,dashed=True)
    theta=np.array(v.MODEL['initial_theta'],float);alpha=theta/(np.abs(theta).sum(1,keepdims=True)+1e-8)
    for e,(cy,col) in enumerate(zip([93,122,151,180],v.E)):
        arr([(122,cy),(130.5,cy)],G,.85,src='expert_bus',dst=f'expert_{e+1}')
        dot(138,cy,6.5,col,True);t(138,cy,f'E{e+1}',7.8,v.contrast(col),True)
        ln([(149,cy),(192,cy)],G,.6,z=7)
        for k,value in enumerate(alpha[e]):
            p=Rectangle((151+k*9.5,cy if value<0 else cy-value*21),6.2,abs(value)*21,
                facecolor=col,edgecolor=G if e==0 else col,lw=.3,zorder=6)
            v.ax.add_patch(p);v.SHAPES.append(p)
        arr([(194,cy),(205,cy)],col,.9)
        vec(208,cy-4,22,8,col)
        arr([(231,cy),(252.5,128 if e<2 else 134)],col,.95,src=f'response_{e+1}',dst='weighted_mixture')
    for k in range(4):t(154+k*9.5,187,str(k),7,G,role='annotation')
    t(183,201,'Residual transform',7.5,G);ln([(199,190),(199,196)],G,.6)
    # Compact weighted sum; pi is part of the operation, not an unweighted Sigma.
    t(265,99,'Weighted\nmixture',7.7,bold=True)
    dot(259,131,7,G);t(259,131,r'$\Sigma_{\pi}$',11)
    arr([(266,131),(273,131)],G,.95,src='weighted_mixture',dst='context_response')
    vec(275,127,12,8,C);t(271,149,r'$R_i^{m,r}$',8,C)
    # Independent r=P and r=S_m invocations supply per-modality integration.
    arr([(281,136),(289,136),(289,160),(263,160),(263,165)],G,.9,
        src='independent_context_responses',dst='relation_integration')
    t(263,176,'Relation\nintegration',8.1,bold=True)
    t(263,191,'per modality',7.3,G)
    for xx,lab,col in [(239,r'$H_m$',T),(258,r'$D_P$',G),(278,r'$D_S$',G)]:
        t(xx+3.5,206,lab,7.5);vec(xx,216,7,7,col)
    t(252,219.5,'+',9);t(271,219.5,'+',9)
    # Generic integration is evaluated separately for m=T and m=V.
    arr([(261.5,224),(261.5,227),(278,227)],T,.9,src='relation_integration_T',dst='U_T_pri')
    arr([(261.5,227),(261.5,249),(278,249)],V,.9,src='relation_integration_V',dst='U_V_pri')
    for m,col,cy in [('T',T,227),('V',V,249)]:
        vec(280,cy-4,11,8,col);t(285,cy+13,rf'$U_{m}^{{\rm pri}}$',7.7,col)
        target_y=233 if m=='T' else 261
        arr([(292,cy),(298,cy),(298,target_y),(303.5,target_y)],col,1,src=f'U_{m}_pri',dst=f'physical_update_{m}')
    # Parallel router is below the response branch, not before expert computation.
    t(177,220,'Same context; two nodes',7.4,G)
    box(76,259,75,27,'Node-wise Router\nShared · Top-2',7.8,bold=True,
        fill=v.tint(T,.06),edge='#A6BDCE')
    for cy,node,weights in [(258,'$i$',v.RI),(274,'$j$',v.RJ)]:
        arr([(151,272.5),(158,272.5),(158,cy+4),(166,cy+4)],G,.85,
            src='shared_router',dst='routing_i' if node=='$i$' else 'routing_j')
        t(161,cy-2,node,7.5);v.weightbar(168,cy,weights,63,8)
    # Short named weight port into weighted sum; it does not select expert execution.
    dot(236,262,1.6,C,True);t(244,262,r'$\pi_i$',8,C)
    arr([(232,262),(234.3,262)],C,.8,True,src='routing_i',dst='pi_i_ref')
    t(281,115,r'$\pi_i$',8,C)
    arr([(278,120),(264,126)],C,.8,True,src='pi_i_ref',dst='weighted_mixture')
    t(180,290,'Node / neighborhood · m · r · C (private: 0)',7.2,G,role='annotation')


def enhancement():
    rect(302,4,152,294,'#FDFEFD','#D8E5DD',.6)
    t(378,16,'B  Cross-modal\ncontext enhancement',9.5,bold=True)
    t(378,35,'Applied in both modality directions',7.5,G)
    t(378,51,'Topology-guided collaboration',8.2,bold=True)
    graph(312,65,.65,V,0);t(324,92,r'$H_s;P$',7.6,V)
    arr([(332,76),(340,76)],C,.85,src='opposite_initial_Hs_P',dst='C')
    vec(342,72,12,8,C);t(348,94,'$C$',8,C)
    rect(365,59,81,40,v.tint(C,.05),'#AFCABB',.65)
    t(405.5,67,'Shared AGE (A)',8.0,bold=True)
    t(408,80,r'$\widetilde B_1=B_1+\beta C$',7.5)
    t(408,93,'Router + C',7.5)
    arr([(355,76),(360,76),(360,80),(365,80)],C,.8,True,src='C',dst='shared_AGE_basis')
    arr([(360,76),(360,93),(365,93)],C,.8,True,src='C',dst='shared_AGE_router')
    t(396,109,r'$H_m,B^P$',7.5,T);arr([(396,104),(396,99)],T,.8,src='original_Hm_P_bases',dst='shared_AGE')
    arr([(417,99),(417,104)],C,.85,src='shared_AGE',dst='new_physical_contribution')
    vec(411,105,12,7,C);t(437,109,r'$D_P^{\rm col}$',7.5,C)
    t(378,126,r'$U_m^{\rm col}=U_m^{\rm pri}+D_{m,P}^{\rm col}-D_{m,P}^{\rm pri}$',7.6)
    t(378,144,'Semantic-guided\nselective refinement',8.3,bold=True)
    t(325,162,r'$U_s^{\rm pri}$',7.5,V)
    t(385,162,r'$H_s,U_s^{\rm pri},S_s$',7.3,V)
    rect(307,170,40,17,'white','#D6E0E6',.5,dashed=True)
    dot(314,179,2.8,V,True);t(314,179,'i',7,INK,True)
    dot(327,179,2.8,T);t(327,179,'i',7,T,True)
    arr([(317,179),(323.5,179)],C,.8)
    vec(336,175,10,7,T)
    ln([(365,174),(375,171),(377,183)],V,.7)
    for p in [(365,174),(375,171),(377,183)]:dot(*p,1.8,V,True);arr([p,(387,179)],C,.75)
    dot(389,179,2.5,T);vec(395,175,10,7,V)
    t(442,178,r'$\varnothing$',15,G)
    t(326,194,'Same-node',7.5);t(383,194,'Semantic neighbor',7.5);t(442,194,'None',7.5)
    # Selector controls are distinct from the two real feature candidates.
    t(346,207,'Soft source allocation',7.5)
    xx=307
    for weight,col in zip(v.SOURCE,[T,V,v.NONE]):
        rect(xx,214,67*weight,7,col,'white',.4,r=0,z=6);xx+=67*weight
    arr([(346,179),(354,179),(354,200),(395,200),(395,224)],C,.8,
        src='same_node_candidate',dst='gated_bounded_update')
    arr([(405,179),(422,179),(422,224)],C,.8,
        src='semantic_candidate',dst='gated_bounded_update')
    arr([(375,217.5),(379,217.5),(379,226),(383,226)],C,.8,True,
        src='source_allocation',dst='gated_bounded_update')
    # Main path crosses B exactly once: private -> physical replacement -> col -> residual refinement.
    t(324,285,r'$D_P^{\rm col}$',7.5,C)
    arr([(324,279),(324,273)],C,.85,src='new_physical_contribution',dst='physical_update')
    box(304,223,40,50,'Physical\nupdate',7.7,fill=v.tint(C,.04),edge='#AFCABB')
    box(383,224,48,50,'Gated &\nbounded update\n'+r'$\Delta_m$',7.5,
        fill=v.tint(C,.04),edge='#AFCABB')
    for m,col,cy in [('T',T,233),('V',V,261)]:
        # A input ports are shifted onto their own target rows without mixing modalities.
        arr([(344,cy),(351,cy)],col,.95,src=f'physical_update_{m}',dst=f'U_{m}_col')
        vec(353,cy-4,11,8,col);t(359,cy+13,rf'$U_{m}^{{\rm col}}$',7.5,col)
        arr([(365,cy),(382,cy)],col,.9,src=f'U_{m}_col',dst=f'refinement_{m}')
        arr([(432,cy),(434.5,cy)],C,.9,src=f'delta_{m}',dst=f'residual_add_{m}')
        plus(438,cy,3.3);arr([(441.5,cy),(444,cy)],col,.9)
        vec(445,cy-4,9,8,col);t(449,cy+13,rf'$F_{m}$',7.8,col)
        arr([(455,cy),(460,cy),(460,239 if m=='T' else 249),(464,239 if m=='T' else 249)],col,.95,
            src=f'F_{m}',dst='modality_fusion')
    # Named state ports keep residuals explicit without crossing the candidate paths.
    t(442,215,r'$U_T^{\rm col}$',7.2,T);arr([(438,221),(438,229.5)],T,.8,src='U_T_col_ref',dst='residual_add_T')
    t(429,286,r'$U_V^{\rm col}$',7.2,V);arr([(429,280),(429,278),(438,278),(438,264.5)],V,.8,src='U_V_col_ref',dst='residual_add_V')


def output():
    t(485,16,'Fusion &\ntasks',9.3,bold=True)
    box(465,231,34,25,'Modality\nfusion',7.7,fill='#F7F9FA',edge='#B3C1CB')
    arr([(482,256),(482,259)],G,.95,src='modality_fusion',dst='Z')
    mat(476,261,13,11,C);t(499,267,'$Z$',8.5,C)
    arr([(482,273),(482,275),(473,275),(473,277.5)],G,.85,src='Z',dst='NC')
    arr([(482,275),(498,275),(500,278)],G,.85,src='Z',dst='LP')
    for x,y,col in [(468,279,T),(473,281,T),(469,285,V),(475,285,V)]:dot(x,y,1.5,col,True)
    ln([(492,279),(501,281),(493,286)],G,.7)
    for p in [(492,279),(501,281),(493,286)]:dot(*p,1.4)
    ln([(492,279),(493,286)],C,.9,dashed=True)
    t(472,293,'NC',7.5,bold=True);t(498,293,'LP',7.5,bold=True)


def export(fig):
    fig.canvas.draw();ren=fig.canvas.get_renderer();inv=v.ax.transData.inverted();ext=[];outside=[];over=[];boxover=[]
    for a,role in v.TEXT:
        b=a.get_window_extent(ren);p=inv.transform([[b.x0,b.y0],[b.x1,b.y1]])
        bb=[min(p[:,0]),min(p[:,1]),max(p[:,0]),max(p[:,1])]
        ext.append({'text':a.get_text(),'fontsize_pt':a.get_fontsize(),'role':role,'bbox_pt':[float(x) for x in bb]})
        if bb[0]<0 or bb[1]<0 or bb[2]>W or bb[3]>H:outside.append(a.get_text())
    for i,a in enumerate(ext):
        for b in ext[i+1:]:
            aa,bb=a['bbox_pt'],b['bbox_pt'];dx=min(aa[2],bb[2])-max(aa[0],bb[0]);dy=min(aa[3],bb[3])-max(aa[1],bb[1])
            if dx>.9 and dy>1.4:over.append([a['text'],b['text'],round(dx*dy,2)])
    for a,(x,y,w,h) in v.BOX_TEXT:
        b=inv.transform([[a.get_window_extent(ren).x0,a.get_window_extent(ren).y0],[a.get_window_extent(ren).x1,a.get_window_extent(ren).y1]])
        if min(b[:,0])<x-.2 or max(b[:,0])>x+w+.2 or min(b[:,1])<y-.5 or max(b[:,1])>y+h+.5:boxover.append(a.get_text())
    qa=ROOT/'qa'
    (qa/'layout_audit.json').write_text(json.dumps({'version':'V4','outside_canvas':outside,'text_bbox_overlap_candidates':over,'box_text_overflow':boxover,'label_extents':ext},indent=2),encoding='utf-8')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig.savefig(ROOT/'figure2.svg',metadata={'Date':None,'Title':'MRAGE Figure 2 V4 — integrated architecture'})
        fig.savefig(ROOT/'figure2_v4.pdf',metadata={'CreationDate':None,'ModDate':None,'Title':'MRAGE Figure 2 V4'})
        fig.savefig(ROOT/'figure2.png',dpi=600);fig.savefig(qa/'figure2_large_preview.png',dpi=200)
    shutil.copyfile(ROOT/'figure2_v4.pdf',ROOT/'figure2.pdf')
    im=Image.open(ROOT/'figure2.png');reading=im.resize((710,round(im.height*710/im.width)),Image.Resampling.LANCZOS)
    reading.save(ROOT/'figure2_reading_size.png');ImageOps.grayscale(reading).save(qa/'figure2_grayscale.png')
    doc=pymupdf.open(ROOT/'figure2.pdf');p=doc[0];p.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False).save(qa/'figure2_pdf_preview.png')
    prev=Image.open(ROOT/'history/v3/figure2_reading_size.png').convert('RGB')
    cmp=Image.new('RGB',(1440,max(prev.height,reading.height)+30),'white');cmp.paste(prev,(0,25));cmp.paste(reading.convert('RGB'),(730,25));d=ImageDraw.Draw(cmp)
    d.text((6,6),'V3',fill=INK);d.text((736,6),'V4 — integrated architecture',fill=INK);cmp.save(qa/'figure2_v3_v4_comparison.png')
    q={'version':'V4','status':'review-ready','architecture':'single_integrated_left_to_right','width_inches':7.1,'height_inches':4.2,
       'png_px':list(im.size),'reading_png_px':list(reading.size),'png_dpi':list(im.info['dpi']),'pdf_page_pt':list(p.rect),
       'pdf_fonts':[{'basefont':f[3],'embedded':bool(doc.extract_font(f[0])[3])} for f in p.get_fonts(full=True)],'pdf_raster_image_count':len(p.get_images()),
       'canonical_pdf_equal_v4':(ROOT/'figure2.pdf').read_bytes()==(ROOT/'figure2_v4.pdf').read_bytes(),
       'nonopaque_scientific_shapes':[a.get_alpha() for a in v.ax.patches if a.get_alpha() not in (None,1.0)],
       'warnings':[str(w.message) for w in caught],'outside_canvas':outside,'text_bbox_overlap_candidates':over,'box_text_overflow':boxover,
       'expert_palette':v.E,'expert_label_foregrounds':[v.contrast(c) for c in v.E],'routing_i':v.RI,'routing_j':v.RJ,'source_weights':v.SOURCE,
       'all_schematic_values':'illustrative, not measured','final_insertion_approved':False,'python':platform.python_version(),'matplotlib':v.matplotlib.__version__}
    (qa/'export_qa.json').write_text(json.dumps(q,indent=2),encoding='utf-8')
    (qa/'dataflow_audit.json').write_text(json.dumps({'architecture':'integrated','independent_contexts':True,'symmetric_directions':True,'relation_integration_terms':['H_m','D_mP_pri','D_mS_pri'],'per_modality_integration':True,'shared_reference_ports':['pi_i','D_P_col','H_m','U_T_col','U_V_col'],'edges':v.FLOWS,'none_feature_candidate':False},indent=2),encoding='utf-8')
    print(json.dumps({k:val for k,val in q.items() if k!='pdf_fonts'},indent=2))


def main():
    v.W=W;v.H=H
    font=next(n for n in v.STYLE['font_priority'] if any(f.name==n for f in font_manager.fontManager.ttflist))
    plt.rcParams.update({'font.family':font,'mathtext.fontset':'stix','font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'mrage-figure2-v4','figure.facecolor':'white','text.color':INK})
    fig=plt.figure(figsize=(7.1,4.2),dpi=150);v.ax=fig.add_axes([0,0,1,1]);v.ax.set(xlim=(0,W),ylim=(H,0));v.ax.axis('off')
    input_projection();adaptive();enhancement();output();export(fig);plt.close(fig)

if __name__=='__main__':main()
