from pathlib import Path
from xml.sax.saxutils import escape
import cairosvg
import re
from PIL import ImageFont
P=Path(__file__).parent
W,H=1440,840
C={'ink':'#273641','line':'#657783','muted':'#61717C','text':'#477BA7','visual':'#CD904D','cross':'#4F9B91','gray':'#9CA9B8','none':'#B2B7BD','corebg':'#F1F6FA','crossbg':'#F2F7F4','border':'#A4B4BE'}
E=['#9CA9B8','#477BA7','#4F9B91','#CD904D']; s=[]
def add(a):s.append(a)
def rect(x,y,w,h,fill='white',stroke='none',sw=1.5,r=5,dash=None):
 add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
def t(x,y,v,sz=19,weight='normal',fill=None,anchor='middle',italic=False):
 sub=dict(zip('₀₁₂₃₄ₜᵥₘᵢ','01234TVmi'))
 sup={'ᵖ':'p','ʳ':'r','ⁱ':'i','ᶜ':'c','ᵒ':'o','ˡ':'l','ᴾ':'P'}
 parts=[]; widths=[]; mode='base'; chunk=''; lastoff=0
 fontfile='/usr/share/fonts/truetype/liberation/LiberationSerif-'+('BoldItalic' if weight=='bold' and italic else 'Bold' if weight=='bold' else 'Italic' if italic else 'Regular')+'.ttf'
 def flush(chunk,mode,lastoff):
  if not chunk:return lastoff
  off=0 if mode=='base' else (sz*.19 if mode=='sub' else -sz*.35)
  small=sz if mode=='base' else sz*.72
  widths.append(ImageFont.truetype(fontfile,round(small*10)).getlength(chunk)/10)
  parts.append(f'<tspan dy="{off-lastoff:.2f}" font-size="{small:.2f}" text-anchor="start">{escape(chunk)}</tspan>')
  return off
 for ch in v:
  new='sub' if ch in sub else 'sup' if ch in sup else 'base'
  if new!=mode:
   lastoff=flush(chunk,mode,lastoff);chunk='';mode=new
  chunk+=sub.get(ch,sup.get(ch,ch))
 flush(chunk,mode,lastoff)
 x=x-sum(widths)*(0.5 if anchor=='middle' else 1 if anchor=='end' else 0)
 add(f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{weight}" fill="{fill or C["ink"]}" text-anchor="start"'+(' font-style="italic"' if italic else '')+'>'+''.join(parts)+'</text>')

def lines(x,y,ss,sz=19,lh=22,weight='normal',fill=None,anchor='middle'):
 for i,a in enumerate(ss):t(x,y+i*lh,a,sz,weight,fill,anchor)
def path(d,col=None,sw=1.8,arrow=True,dash=None,opacity=1):
 col=col or C['line']; marker='green' if col==C['cross'] else 'arrow'
 add(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" opacity="{opacity}"'+(f' marker-end="url(#{marker})"' if arrow else '')+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
def circ(x,y,r,fill='white',stroke=None,sw=1.6):add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke or C["line"]}" stroke-width="{sw}"/>')
def box(x,y,w,h,ss,fill='white',stroke=None,sz=19,weight='normal',lh=22):
 rect(x,y,w,h,fill,stroke or C['border']);lines(x+w/2,y+h/2-(len(ss)-1)*lh/2+sz*.33,ss,sz,lh,weight)
def chip(x,y,w,h,label,col,fill='white',sz=18):rect(x,y,w,h,fill,col,1.4,3);t(x+w/2,y+h/2+sz*.33,label,sz,'bold',col)
def graph(x,y,col,typ=0,scale=1):
 pts=[(0,16),(40,0),(81,17),(18,53),(67,57)]; edges=[[(0,1),(0,3),(1,2),(1,3),(2,4),(3,4)],[(0,2),(0,3),(1,3),(1,4),(2,3)],[(0,1),(0,4),(1,2),(2,4),(3,4)]][typ]
 for a,b in edges:path(f'M{x+pts[a][0]*scale} {y+pts[a][1]*scale} L{x+pts[b][0]*scale} {y+pts[b][1]*scale}',col,1.8,False)
 for i,(px,py) in enumerate(pts):circ(x+px*scale,y+py*scale,5.3*scale,col if i==1 else 'white',col,1.5)
def matrix(x,y,w,h,col):
 rect(x+4,y-4,w,h,'white',col,1,1);rect(x,y,w,h,col,'none',1,1)
 for j in range(1,5):path(f'M{x+j*w/5} {y} v{h}','#FFFFFF',.9,False,opacity=.9)
 for j in range(1,2):path(f'M{x} {y+j*h/2} h{w}','#FFFFFF',.8,False,opacity=.75)
def ref(x,y,label):circ(x,y,10,'white',C['muted'],1.5);t(x,y+5,label,14,'bold',C['muted'])
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Liberation Serif, STIX, serif">')
add('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z" fill="#657783"/></marker><marker id="green" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z" fill="#4F9B91"/></marker></defs>')
rect(0,0,W,H,'white',r=0)
# TOP: compact state overview, no duplicated internal calculations
rect(14,12,1412,258,'#FFFFFF','#BCC7CE',1.4,9)
t(30,38,'Overall data flow',23,'bold',anchor='start')
# zones
rect(24,49,192,207,'#F6F8FA','#D1D9DF',1.2,6); t(120,73,'Input MAG',21,'bold')
graph(49,86,C['muted'],0,.74)
# modal attribute tiles as examples
rect(133,87,68,24,'#E3EDF5',C['text'],1.2,3);t(167,104,'Text',17,'bold',C['text'])
rect(133,117,68,24,'#F5E8D6',C['visual'],1.2,3);t(167,134,'Visual',17,'bold',C['visual'])
t(120,161,'Observed topology P',18);t(120,182,'Feature KNN: Sₜ, Sᵥ',17,fill=C['muted'])
# input projected H arrow forks at x223, H boxes separate from input block
rect(227,49,400,207,C['corebg'],'#9FB8CA',1.5,6)
t(427,73,'Adaptive graph experts',22,'bold');ref(608,66,'A')
rect(639,49,626,207,C['crossbg'],'#A9BFB3',1.5,6)
t(952,73,'Cross-modal context enhancement',22,'bold');ref(1245,66,'B')
# lane centers, group headers avoid collision
for j,(m,col,y) in enumerate([('T',C['text'],121),('V',C['visual'],207)]):
 other='V' if m=='T' else 'T'; sub='ₜ' if m=='T' else 'ᵥ'
 t(40,y+76 if j==0 else y+35,'',15)
 # projected feature lane
 chip(237,y-20,65,40,f'H{sub}',col,'white',21)
 path(f'M216 {y} H235',col,1.7)
 # branch two AGE calls, each is same shared module
 for dy,r in [(-23,'P'),(23,'S')]:
  box(327,y+dy-17,111,34,[f'AGE({r}, 0)'],'white','#9FB8CA',17)
  path(f'M302 {y} H314 V{y+dy} H325',col,1.6)
  path(f'M438 {y+dy} H448 V{y}',col,1.6,False)
 box(450,y-25,85,50,['Relation','mix + H'],'white','#9FB8CA',16,lh=18)
 path(f'M448 {y} H450',col,1.4)
 chip(552,y-20,65,40,'Uᵖʳⁱ'+sub,col,'white',20)
 path(f'M535 {y} H550',col,1.6)
 # state input enters physical update and refinement, NOT AGE directly
 box(650,y-26,187,52,['Physical contribution','update  ·  shared AGE'],'white','#A4BEB0',17,lh=20)
 path(f'M617 {y} H648',col,1.7)
 chip(851,y-20,70,40,'Uᶜᵒˡ'+sub,col,'white',20)
 path(f'M837 {y} H849',col,1.6)
 box(935,y-26,188,52,['Selective semantic','refinement'],'white','#A4BEB0',17,lh=20)
 path(f'M921 {y} H933',col,1.6)
 chip(1138,y-20,56,40,'F'+sub,col,'white',21)
 path(f'M1123 {y} H1136',col,1.6)
 path(f'M1194 {y} H1278 V162 H1292',col,1.7)
 # named side-input ports in lane, labels aligned between rows
 if j==0:
  t(743,164,'from Hᵥ, P',16,fill=C['cross']);t(1029,164,'from Hᵥ, Uᵖʳⁱᵥ, Sᵥ',16,fill=C['cross'])
 else:
  t(743,248,'from Hₜ, P',16,fill=C['cross']);t(1029,248,'from Hₜ, Uᵖʳⁱₜ, Sₜ',16,fill=C['cross'])
# cross-lane data references indicated by text, graph constructed from raw features
box(1293,120,118,84,['Fusion','Z','NC / LP'],'#F2F5F7','#9DAEB9',20,'bold',23)
t(120,224,'Text / visual',17,fill=C['muted']);t(120,244,'projection → H',17,fill=C['muted'])
# legend at top inter-panel line
ref(30,287,'A'); t(48,293,'Shared operator detail (all AGE calls)',17,fill=C['muted'],anchor='start')
ref(895,287,'B');t(913,293,'Cross-modal enhancement detail',17,fill=C['muted'],anchor='start')
# CORE: large dominant mechanism
rect(14,306,864,486,C['corebg'],'#91ADC1',1.6,8)
t(34,334,'A   Modality–relation adaptive graph experts',25,'bold',anchor='start')
t(34,357,'Shared filtering capacity, context-specific composition',18,fill=C['muted'],anchor='start',italic=True)
# basis area x30..245
rect(28,372,219,231,'white','#B6C6D1',1.25,5)
t(137,395,'Relation-specific bases',19,'bold')
graph(48,417,C['muted'],0,.63);t(153,432,'Physical P',18,'bold');t(153,454,'orders 0–3',17,fill=C['muted'])
for k in range(4):matrix(42+k*49,473,39,20,'#ABC3D5');t(61+k*49,512,f'B{k}',17)
graph(48,528,C['text'],1,.55);t(156,539,'Semantic Sₘ',18,'bold');t(156,559,'orders 0–1',17,fill=C['muted'])
for k in range(2):matrix(109+k*51,572,40,17,'#ABC3D5')
t(60,590,'B₀, B₁',16,fill=C['muted'])
# input is one relation at a time: fork from basis panel as collection via named label
path('M247 480 H268',C['line'],2.0)
# expert bank
rect(270,372,299,231,'white','#8BA9BD',1.5,5,'5 3')
t(419,396,'One shared expert bank',21,'bold')
vals=[[.62,-.27,.18,-.09],[-.31,.57,-.11,.19],[.22,.16,-.53,.29],[-.18,-.23,.37,.46]]
for i,(col,vs) in enumerate(zip(E,vals)):
 y=409+i*45
 rect(279,y,280,39,'#FAFBFC',col,1.4,4)
 rect(279,y,45,39,col,'none',1,3);t(301.5,y+25,f'E{i+1}',21,'bold','white' if i in (1,2) else C['ink'])
 path(f'M338 {y+20} H446','#AEBAC4',.9,False)
 for k,v in enumerate(vs):
  ht=abs(v)*24;rect(343+k*25,y+20-max(v,0)*24,16,ht,col,'none',r=0)
 t(502,y+25,'MLP + LN',17)
# connections to mix, faded zero weights shown on unused experts
for i,col in enumerate(E):
 y=428.5+i*45; active=i in (1,3)
 path(f'M569 {y} H608',col,2.1 if active else 1.3,False,opacity=1 if active else .4)
 circ(620,y,11,'white',col,1.6);t(620,y+6,'×',19,'bold',col)
 t(651,y+6,'π'+['₁','₂','₃','₄'][i] if active else '0',18,fill=col)
 path(f'M669 {y} L727 496',col,2.0 if active else 1.1,False,opacity=1 if active else .35)
circ(740,496,16,'white',C['line'],1.7);t(740,504,'Σ',25,'bold');path('M756 496 H785',C['line'],2)
matrix(790,478,67,34,'#94AEC2');t(824,539,'Rᵢ',22,'bold');t(824,560,'Adaptive',17);t(824,579,'response',17)
t(718,395,'Top-2 weighted mixture',18,'bold')
# router x30..870 lower; dashed line explicitly weights, no input confusion
rect(28,617,836,162,'#FFFFFF','#B6C6D1',1.25,5)
t(41,642,'Node-wise routing',20,'bold',anchor='start')
box(39,656,218,109,['Hᵢ, B₁, B₁ − Hᵢ','Modality & relation IDs','Optional cross-context Cᵢ'],'#F5F7F9','#BAC8D1',18,lh=26)
box(280,677,169,61,['Context-aware','router (shared)'],'#DDE9F3','#8BA9BD',19,'bold',22);path('M257 707 H278',C['line'],1.8)
path('M449 707 H469',C['line'],1.8)
box(471,677,101,61,['Top-2','softmax'],'#E8F0F6','#9EB6C9',18,'bold',22)
path('M572 707 H594',C['line'],1.8)
# selected weights schematic for two nodes
for i,(name,weights) in enumerate([('Node i',[0,.38,0,.62]),('Node j',[.52,0,.48,0])]):
 y=662+i*55;t(602,y+10,name,17,'bold',anchor='start');start=664
 for c,v in zip(E,weights):
  if v: rect(start,y+16,v*187,19,c,'white',.7,0);start+=v*187
 t(758,y+53 if i==0 else y+51,'',14)
# dashed weight control arrow from upper bar to multiplication rows, route to right side of experts through clear gutter
path('M608 580 V590 H675 V580',C['cross'],1.5,False);path('M756 662 V608 H641 V592',C['cross'],1.8,True,'5 4');t(754,605,'πᵢ',17,'bold',C['cross'])
t(696,773,'Illustrative routing weights',15,fill=C['muted'])
# ENHANCEMENT detailed right side; one parent region
rect(890,306,536,486,C['crossbg'],'#96B5A4',1.6,8)
t(907,334,'B   Cross-modal context enhancement',23,'bold',anchor='start')
# early section
rect(904,348,508,211,'white','#B9CDC0',1.2,6)
t(919,373,'Topology-guided collaboration',20,'bold',anchor='start')
box(918,386,98,33,['H (source)'],'#F5F7F8','#B4C1C9',16)
box(1029,386,197,33,['Project + P aggregate'],'#EDF5F1','#A4BFB0',17)
box(1239,386,157,33,['Aligned context C'],'#DCEDE5','#82AB99',18,'bold')
path('M1016 402 H1027',C['line'],1.6);path('M1226 402 H1237',C['line'],1.6)
# C branches, separate named original basis/router inputs
box(919,444,219,38,['B₁ + βC  (only order 1)'],'#EDF5F1','#A4BFB0',16)
box(1150,444,246,38,['Router: existing inputs + C'],'#EDF5F1','#A4BFB0',16)
path('M1317 419 V431 H1029 V442',C['cross'],1.6,True,'4 3');path('M1317 431 H1273 V442',C['cross'],1.6,True,'4 3')
box(1001,491,308,29,['Reuse AGE → collaborative P response'],'#E1EDF4','#9EB7C9',17,'bold')
path('M1029 482 V486 H1100 V489',C['line'],1.4);path('M1273 482 V486 H1211 V489',C['line'],1.4)
t(1158,545,'Uᶜᵒˡ = Uᵖʳⁱ + Dᴾᶜᵒˡ − Dᴾᵖʳⁱ',20,'bold')
path('M1155 520 V527',C['line'],1.4)
# late section
rect(904,570,508,209,'white','#B9CDC0',1.2,6)
t(919,595,'Semantic-guided selective refinement',20,'bold',anchor='start')
t(1158,616,'Source: H, Uᵖʳⁱ, S   |   Target: Uᶜᵒˡ',17,fill=C['muted'])
for i,(n,sub,col,w) in enumerate([('Same-node','source Uᵖʳⁱ',C['text'],145),('Semantic neighbor','source S attention',C['visual'],181),('None','zero update',C['none'],126)]):
 x=[918,1073,1264][i];rect(x,628,w,44,'white',col,1.6,4);t(x+w/2,646,n,17,'bold',C['ink']);t(x+w/2,664,sub,15,fill=C['muted'])
 path(f'M{x+w/2} 672 V679 H1158',C['line'],1.2,False)

box(918,688,170,39,['Soft source allocation'],'#F2F6F9','#B0C0CC',17,'bold')
# shift flow to selector center by path from merge
# clear direct vertical down to selector via horizontal at y680
path('M1158 679 H1003 V686',C['line'],1.6)
box(1101,688,164,39,['Gate + norm bound'],'#EDF5F1','#A4BFB0',17)
path('M1088 707 H1099',C['line'],1.6)
circ(1288,707,11,'white',C['line']);t(1288,713,'+',22,'bold');path('M1265 707 H1275',C['line'],1.6)
path('M1288 742 V720',C['line'],1.5);t(1288,759,'Uᶜᵒˡ',17)
path('M1299 707 H1323',C['line'],1.6);chip(1325,689,72,36,'F',C['cross'],'white',20)
t(918,755,'None reduces acceptance; not a hard choice.',16,fill=C['muted'],anchor='start')
# footer legend, avoid overdecorating
path('M29 810 H69',C['line'],1.8);t(78,816,'Feature / state flow',17,anchor='start')
path('M285 810 H325',C['cross'],1.8,True,'5 4');t(334,816,'Condition / weight',17,anchor='start')
t(704,816,'A = same shared AGE and router in every call',17,fill=C['muted'])
t(1410,816,'Details shown for either target modality.',17,fill=C['muted'],anchor='end')
add('</svg>')
svg='\n'.join(s);(P/'Figure2_MRAGE_design_v0.svg').write_text(svg,encoding='utf-8')
cairosvg.svg2png(bytestring=svg.encode(),write_to=str(P/'Figure2_MRAGE_design_v0.png'),output_width=2160,output_height=1260)
