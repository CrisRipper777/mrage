"""Independent delivered-file preflight. Run after draw_figure2.py."""
from pathlib import Path
import hashlib
import json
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
doc=pymupdf.open(root/'figure2.pdf')
assert len(doc)==1 and np.allclose([doc[0].rect.width,doc[0].rect.height],[511.2,302.4],atol=.001)
assert not doc[0].get_images()
assert all(doc.extract_font(f[0])[3] for f in doc[0].get_fonts(full=True))
assert not qa['warnings'] and not qa['outside_canvas'] and not qa['box_text_overflow']
assert not qa['text_bbox_overlap_candidates']
assert qa['expert_palette'] == ['#BBC4CD','#477BA7','#4F9B91','#CD904D']
for row in (qa['routing_i'],qa['routing_j']):
    assert sum(w>0 for w in row)==2 and abs(sum(row)-1)<1e-12
assert qa['routing_i']==[0,.6,0,.4]

checks=['extracted Figure 2 constants reference the audited formal model/style Git blobs',
        '600 DPI PNG size and metadata verified',
        '710 px preview size verified',
        'editable SVG text retained, no embedded raster image',
        'PDF one page, correct physical size, zero raster images, all fonts embedded',
        'no missing-glyph warning, text clipping, box overflow, or text-bbox overlap candidate',
        'formal expert color mapping verified',
        'two illustrative Top-2 routing vectors normalized and node i matches the mixture']
result={'passed':True,'checks':checks,'limits':'Automatic preflight supplements manual visual and scientific review.'}
(root/'qa/verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
