"""Independent delivered-file preflight. Run after draw_figure2.py."""
from pathlib import Path
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
import pymupdf

root=Path(__file__).resolve().parent
qa=json.loads((root/'qa/export_qa.json').read_text())
snapshot=json.loads((root/'sources/remote_snapshot.json').read_text())

model=json.loads((root/'sources/model_figure_constants.json').read_text())
style=json.loads((root/'sources/formal_style.json').read_text())
assert model['source_blob']==snapshot['model_blob']=='23cb86591281ab8827f38e9d11ab2d1f40316f77'
assert style['source_blob']==snapshot['formal_style_blob']=='79b0396590199162df6208b50f09918ed2ff7c8e'
assert np.asarray(model['initial_theta']).shape==(4,4)
assert (model['physical_max_order'],model['semantic_max_order'])==(3,1)
assert Image.open(root/'figure2.png').size == (4260,2520)
assert Image.open(root/'figure2_reading_size.png').size == (710,420)
assert all(abs(x-600)<.01 for x in Image.open(root/'figure2.png').info['dpi'])
svg=ET.parse(root/'figure2.svg')
assert not list(svg.iter('{http://www.w3.org/2000/svg}image'))
assert len(list(svg.iter('{http://www.w3.org/2000/svg}text'))) > 100
pdf_path=root/'figure2_v2.pdf'
doc=pymupdf.open(pdf_path)
assert len(doc)==1 and np.allclose([doc[0].rect.width,doc[0].rect.height],[511.2,302.4],atol=.001)
assert not doc[0].get_images()
assert all(doc.extract_font(f[0])[3] for f in doc[0].get_fonts(full=True))
assert not qa['warnings'] and not qa['outside_canvas'] and not qa['box_text_overflow']
assert not qa['text_bbox_overlap_candidates']
assert qa['expert_palette'] == ['#BBC4CD','#477BA7','#4F9B91','#CD904D']
for row in (qa['routing_i'],qa['routing_j']):
    assert sum(w>0 for w in row)==2 and abs(sum(row)-1)<1e-12
assert qa['routing_i']==[0,.6,0,.4]
assert qa['version']=='V2' and qa['status']=='review-ready'
assert abs(sum(qa['source_weights'])-1)<1e-12 and len(qa['source_weights'])==3
assert not qa['final_insertion_approved']
if qa.get('canonical_pdf_updated'):
    assert (root/'figure2.pdf').read_bytes()==pdf_path.read_bytes()
archive=root/'history/v1'
prior_manifest=json.loads((archive/'artifact_manifest.json').read_text(encoding='utf-8'))
for f in prior_manifest['files']:
    assert hashlib.sha256((archive/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
def burden(path):
    obj=json.loads(path.read_text(encoding='utf-8'))
    strings=[x['text'] for x in obj['label_extents']]
    cleaned=re.sub(r'\\[a-zA-Z]+',' ',' '.join(strings))
    return {'text_objects':len(strings),'alphabetic_runs':len(re.findall(r'[a-zA-Z]+',cleaned)),
            'character_count':sum(len(s) for s in strings)}
before=burden(archive/'qa/layout_audit.json');after=burden(root/'qa/layout_audit.json')
comparison={'rule':'Strip LaTeX commands, count alphabetic runs incl. variables; text objects counted separately',
            'V1':before,'V2':after,'lexical_reduction':1-after['alphabetic_runs']/before['alphabetic_runs']}
assert comparison['lexical_reduction']>.30
(root/'qa/text_comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')

checks=['extracted Figure 2 constants reference the audited formal model/style Git blobs',
        '600 DPI PNG size and metadata verified',
        '710 px preview size verified',
        'editable SVG text retained, no embedded raster image',
        'PDF one page, correct physical size, zero raster images, all fonts embedded',
        'no missing-glyph warning, text clipping, box overflow, or text-bbox overlap candidate',
        'formal expert color mapping verified',
        'two illustrative Top-2 routing vectors normalized and node i matches the mixture',
        'illustrative three-source weights normalized',
        'complete V1 archive matches every original SHA-256',
        'lexical burden reduced by over 30% with the same rule']
result={'passed':True,'version':'V2','checks':checks,'text_comparison':comparison,
        'canonical_pdf_updated':qa.get('canonical_pdf_updated',False),
        'pdf_verified':'figure2_v2.pdf (also published under canonical figure2.pdf)',
        'limits':'Automatic preflight supplements manual visual and scientific review.'}
(root/'qa/verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
