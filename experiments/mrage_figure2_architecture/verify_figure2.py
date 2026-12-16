"""Public Figure 2 V3.3 finalization export and geometry preflight.
Detailed scientific review records remain local outside this package.
"""
from pathlib import Path
import json,hashlib,re,math
import numpy as np
from PIL import Image
import pymupdf
import xml.etree.ElementTree as ET
import draw_figure2_manuscript as drawing

root=Path(__file__).resolve().parent
q=json.loads((root/'qa/export_qa.json').read_text(encoding='utf-8'))
assert q['version']=='V3.3 Finalization' and q['status']=='manuscript-final-candidate' and not q['final_insertion_approved']
for key in ['warnings','outside_canvas','box_text_overflow','text_bbox_overlap_candidates','nonopaque_scientific_shapes']:
    assert not q[key],key
assert Image.open(root/'figure2.png').size==(4260,2820)
assert Image.open(root/'figure2_reading_size.png').size==(710,470)
assert all(abs(v-600)<.01 for v in Image.open(root/'figure2.png').info['dpi'])
assert (root/'figure2.pdf').read_bytes()==(root/'figure2_manuscript.pdf').read_bytes()
doc=pymupdf.open(root/'figure2.pdf')
assert len(doc)==1 and np.allclose([doc[0].rect.width,doc[0].rect.height],[511.2,338.4],atol=.001)
assert not doc[0].get_images()
assert all(doc.extract_font(f[0])[3] for f in doc[0].get_fonts(full=True))
svg=(root/'figure2.svg').read_text(encoding='utf-8');tree=ET.fromstring(svg)
assert not list(tree.iter('{http://www.w3.org/2000/svg}image'))
assert len(list(tree.iter('{http://www.w3.org/2000/svg}text')))>100
assert not re.search(r'(?:fill|stroke)-opacity',svg)
assert (root/'draw_figure2_v3_2.py').read_bytes()==(root/'history/v3_2/draw_figure2_v3_2.py').read_bytes()
assert (root/'figure2_v3_2.pdf').read_bytes()==(root/'history/v3_2/figure2_v3_2.pdf').read_bytes()
assert (root/'draw_figure2_final.py').read_bytes()==(root/'history/v3_2_final/draw_figure2_final.py').read_bytes()
assert (root/'figure2_final.pdf').read_bytes()==(root/'history/v3_2_final/figure2_final.pdf').read_bytes()
assert (root/'draw_figure2_v3_3.py').read_bytes()==(root/'history/v3_3/draw_figure2_v3_3.py').read_bytes()
assert (root/'figure2_v3_3.pdf').read_bytes()==(root/'history/v3_3/figure2_v3_3.pdf').read_bytes()
for suffix in ['pdf','svg','png']:assert (root/('figure2.'+suffix)).read_bytes()==(root/('figure2_manuscript.'+suffix)).read_bytes()
assert json.loads((root/'qa/finalization_delta_audit.json').read_text())['frozen_body_pixel_identical']
archives={}
for version in ['v1','v2','v3','v4','v3_1','v3_2','v3_2_final','v3_3']:
    archive=root/'history'/version
    manifest=json.loads((archive/'artifact_manifest.json').read_text(encoding='utf-8'))
    for f in manifest['files']:
        assert hashlib.sha256((archive/f['path']).read_bytes()).hexdigest()==f['sha256']
    archives[version]=len(manifest['files'])
fig=drawing.build_figure();fig.canvas.draw()
renderer=fig.canvas.get_renderer();transform=drawing.ax.transData.inverted();bounds=[]
for artist,role in drawing.TEXT:
    if role=='inline-flow-label':continue  # Intentional value labels sit on their own flow.
    box=artist.get_window_extent(renderer);points=transform.transform([[box.x0,box.y0],[box.x1,box.y1]])
    bounds.append((artist.get_text(),[min(points[:,0]),min(points[:,1]),max(points[:,0]),max(points[:,1])]))
crossings=0
for path in drawing.FLOWS:
    for a,b in zip(path['points'],path['points'][1:]):
        dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
        if length<2:continue
        for label,box in bounds:
            if label in ['i','+']:continue
            x0,y0,x1,y1=box;x0+=.5;y0+=.5;x1-=.5;y1-=.5;lo,hi=0.,1.
            for pos,delta,mn,mx in [(a[0],dx,x0,x1),(a[1],dy,y0,y1)]:
                if abs(delta)<1e-8:
                    if not mn<=pos<=mx:lo,hi=1,0;break
                else:
                    l,h=sorted([(mn-pos)/delta,(mx-pos)/delta]);lo=max(lo,l);hi=min(hi,h)
            if hi>lo and (hi-lo)*length>1.2:crossings+=1
assert crossings==0
labels=len(drawing.TEXT);inline_labels=sum(role=='inline-flow-label' for _,role in drawing.TEXT);drawing.plt.close(fig)
science=json.loads((root/'qa/scientific_checklist.json').read_text(encoding='utf-8'))
assert science['item_count']==science['passed_count']==25 and science['failed_count']==0
result={'version':'V3.3 Finalization','passed':True,'pdfs_byte_identical':True,'vector_pdf':True,'all_fonts_embedded':True,'editable_svg_text':True,'png_dpi':600,'archives_verified':archives,'text_objects_measured':labels,'intentional_inline_flow_labels':inline_labels,'unrelated_arrow_text_crossings':crossings,'manual_acceptance_count':25,'scope':'Export/geometry preflight plus author-acceptance summary; detailed review retained locally'}
(root/'qa/verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
