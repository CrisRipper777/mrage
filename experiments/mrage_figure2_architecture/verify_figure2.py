"""Independent V3.1 delivered-file preflight; supplements human visual/scientific review."""
from pathlib import Path
import hashlib, json, re, math
import numpy as np
from PIL import Image
import pymupdf
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parent
q=json.loads((root/'qa/export_qa.json').read_text(encoding='utf-8'))
assert q['version']=='V3.1' and q['status']=='review-ready' and not q['final_insertion_approved']
assert json.loads((root/'qa/dataflow_audit.json').read_text())['architecture']=='V3_overview_plus_AB'
assert not q['warnings'] and not q['outside_canvas'] and not q['box_text_overflow']
assert not q['text_bbox_overlap_candidates'] and not q['nonopaque_scientific_shapes']
assert Image.open(root/'figure2.png').size==(4260,2820)
assert Image.open(root/'figure2_reading_size.png').size==(710,470)
assert all(abs(x-600)<.01 for x in Image.open(root/'figure2.png').info['dpi'])
assert (root/'figure2.pdf').read_bytes()==(root/'figure2_v3_1.pdf').read_bytes()
doc=pymupdf.open(root/'figure2.pdf')
assert len(doc)==1 and np.allclose([doc[0].rect.width,doc[0].rect.height],[511.2,338.4],atol=.001)
assert not doc[0].get_images()
assert all(doc.extract_font(f[0])[3] for f in doc[0].get_fonts(full=True))
svg=(root/'figure2.svg').read_text(encoding='utf-8')
tree=ET.fromstring(svg)
assert not list(tree.iter('{http://www.w3.org/2000/svg}image'))
assert len(list(tree.iter('{http://www.w3.org/2000/svg}text')))>100
assert not re.search(r'(?:fill|stroke)-opacity',svg)
assert q['expert_palette']==['#BBC4CD','#477BA7','#4F9B91','#CD904D']
for weights in [q['routing_i'],q['routing_j']]:
    assert sum(x>0 for x in weights)==2 and abs(sum(weights)-1)<1e-12
assert q['routing_i']==[0,.6,0,.4] and q['routing_j']==[.35,0,.65,0]
assert len(q['source_weights'])==3 and abs(sum(q['source_weights'])-1)<1e-12

flow=json.loads((root/'qa/dataflow_audit.json').read_text())
edges=flow['edges']
for i in range(1,5):
    assert any(e['source']==f'response_{i}' and e['target']=='weighted_mixture' and e['type']=='feature' for e in edges)
assert any(e['source']=='routing_i' and e['target']=='pi_i_reference' and e['type']=='condition' for e in edges)
assert any(e['source']=='pi_i_reference' and e['target']=='weighted_mixture' and e['type']=='condition' for e in edges)
assert not any(e['source']=='routing_j' and e['target'] in ['weighted_mixture','R_i'] for e in edges)
assert not any(e['source']=='none_option' and e['type']=='feature' for e in edges)
assert any(e['source']=='same_node_candidate' and e['type']=='feature' for e in edges)
assert any(e['source']=='semantic_candidate' and e['type']=='feature' for e in edges)
assert any(e['source']=='source_allocation' and e['target']=='weighted_candidate' and e['type']=='condition' for e in edges)
assert any(e['source']=='C' and e['target']=='shared_AGE_basis' for e in edges)
assert any(e['source']=='C' and e['target']=='shared_AGE_router' for e in edges)
assert any(e['source']=='original_Hm_physical_bases' and e['target']=='shared_AGE' for e in edges)
assert flow['independent_contexts'] and flow['symmetric_directions']
for m in ['T','V']:
    assert any(e['source']==f'H_{m}' and e['target']==f'relation_sum_{m}' for e in edges)
    assert sum(e['source']==f'H_{m}' and str(e['target']).startswith(f'AGE_{m}_') for e in edges)==2
    assert any(e['source']==f'F_{m}' and e['target']=='fusion' for e in edges)
assert any(e['source']=='allocated_candidate' and e['target']=='gated_bounded_update' for e in edges)
assert any(e['source']=='target_Ucol' and e['target']=='residual_addition' for e in edges)
assert any(e['source']=='delta' and e['target']=='residual_addition' for e in edges)
assert all(json.loads((root/'qa/v3_reproduction.json').read_text())['identical_reproductions'].values())

archives={}
for version in ['v1','v2','v3','v4']:
    a=root/'history'/version
    m=json.loads((a/'artifact_manifest.json').read_text(encoding='utf-8'))
    for f in m['files']:
        assert hashlib.sha256((a/f['path']).read_bytes()).hexdigest()==f['sha256'],(version,f['path'])
    archives[version]=len(m['files'])

snap=json.loads((root/'sources/remote_snapshot.json').read_text(encoding='utf-8'))
model=json.loads((root/'sources/model_figure_constants.json').read_text(encoding='utf-8'))
assert snap['model_blob']==model['source_blob']=='23cb86591281ab8827f38e9d11ab2d1f40316f77'
science=json.loads((root/'qa/scientific_checklist.json').read_text(encoding='utf-8'))
assert science['item_count']==25 and all(x['status']=='PASS' for x in science['items'])

def burden(path):
    o=json.loads(path.read_text(encoding='utf-8'))
    text=' '.join(x['text'] for x in o['label_extents'])
    return {'text_objects':len(o['label_extents']),
            'alphabetic_runs':len(re.findall(r'[a-zA-Z]+',re.sub(r'\\[a-zA-Z]+',' ',text)))}
comparison={'rule':'Strip LaTeX command names then count alphabetic runs; no V3.1 reduction target',
            'V3':burden(root/'history/v3/qa/layout_audit.json'),'V3.1':burden(root/'qa/layout_audit.json')}
(root/'qa/text_comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')

def lum(h):
    a=np.array([int(h[i:i+2],16)/255 for i in [1,3,5]])
    a=np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
    return float(a@[.2126,.7152,.0722])
def ratio(a,b):
    x,y=sorted([lum(a),lum(b)]);return (y+.05)/(x+.05)
contrast=[]
for i,(col,fg) in enumerate(zip(q['expert_palette'],q['expert_label_foregrounds'])):
    actual='#FFFFFF' if fg=='white' else fg
    actual_ratio=ratio(actual,col)
    assert actual_ratio>=4.5
    contrast.append({'expert':f'E{i+1}','fill':col,'foreground':fg,'contrast_ratio':round(actual_ratio,3)})
labels=json.loads((root/'qa/layout_audit.json').read_text(encoding='utf-8'))['label_extents']
crossings=[]
for edge in edges:
    for a,b in zip(edge['points'],edge['points'][1:]):
        dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
        if length<2:continue
        for obj in labels:
            if obj['text'] in ['i','+']:continue
            x0,y0,x1,y1=obj['bbox_pt'];x0+=.5;y0+=.5;x1-=.5;y1-=.5
            low,high=0.,1.
            for pos,delta,mn,mx in [(a[0],dx,x0,x1),(a[1],dy,y0,y1)]:
                if abs(delta)<1e-8:
                    if not mn<=pos<=mx:low,high=1,0;break
                else:
                    l,h=sorted([(mn-pos)/delta,(mx-pos)/delta]);low=max(low,l);high=min(high,h)
            if high>low and (high-low)*length>1.2:
                crossings.append({'source':edge['source'],'target':edge['target'],'text':obj['text'],'length_pt':round((high-low)*length,2)})
assert not crossings,crossings
(root/'qa/arrow_text_audit.json').write_text(json.dumps({'crossings':crossings,'report_threshold_pt':1.2,'text_box_inset_pt':.5},indent=2),encoding='utf-8')
result={'version':'V3.1','passed':True,'pdfs_byte_identical':True,'archives_verified':archives,
        'flow_checks':'4 responses + matching pi_i control ports; independent P/S calls + H residual; final fusion; dual C; real candidates + weights; Ucol residual',
        'unrelated_arrow_text_crossings':crossings,
        'opacity':'No nonopaque scientific patches or SVG fill/stroke opacity',
        'expert_foreground_contrast':contrast,
        'limits':'Source checklist and visual review are manual evidence; file/dataflow assertions do not prove aesthetics.'}
(root/'qa/verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
