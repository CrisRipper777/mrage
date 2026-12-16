"""Reproducible local-structure comparison of rendered Figure 2 artists.
Counts conceptual objects rather than grid-cell decoration. No model execution.
"""
from pathlib import Path
import json,re,math
import draw_figure2_final as baseline
import draw_figure2_v3_3 as current

root=Path(__file__).resolve().parent
def measure(d):
    fig=d.build_figure()
    texts=[a.get_text() for a,_ in d.TEXT if a.get_position()[0]>=316 and 218<=a.get_position()[1]<=330]
    arrows=[e for e in d.FLOWS if all(316<=x<=505 and 218<=y<=330 for x,y in e['points'])]
    rectangles=[p for p in d.SHAPES if isinstance(p,d.Rectangle)]
    candidate=sum(p.get_width()==13 and p.get_height()==8 and p.get_x()>=316 and 240<=p.get_y()<260 for p in rectangles)
    intermediate=sum(p.get_width()==15 and p.get_height()==8 and p.get_x()>=316 and 280<=p.get_y()<310 for p in rectangles)
    nodes=[p for p in d.SHAPES if isinstance(p,d.Circle) and p.center[0]>=316 and p.center[1]>=280 and p.radius>=3.4]
    operation_nodes=sum(p.center[1]<310 for p in nodes)
    boxes=[p for p in d.SHAPES if isinstance(p,d.FancyBboxPatch) and p.get_x()>=316 and p.get_y()>=270 and p.get_width()>30 and p.get_height()>10 and p.get_y()+p.get_height()<=330]
    target=sum(s==r'$U_m^{\rm col}$' for s in texts)
    result={'independent_candidate_vectors':int(candidate),'other_intermediate_vectors':int(intermediate),
            'independent_computation_nodes_including_addition':len(nodes),'intermediate_operation_nodes':int(operation_nodes),
            'functional_module_boxes':len(boxes),'target_state_labels':target,'duplicate_target_state_labels':max(target-1,0),
            'feature_arrows':sum(e['type']=='feature' for e in arrows),'conditioning_arrows':sum(e['type']=='condition' for e in arrows),
            'all_arrows':len(arrows),'arrow_segments':sum(len(e['points'])-1 for e in arrows),
            'total_arrow_length_pt':round(sum(math.dist(a,b) for e in arrows for a,b in zip(e['points'],e['points'][1:])),2),
            'text_objects':len(texts),'alphabetic_runs':len(re.findall('[a-zA-Z]+',re.sub(r'\\[a-zA-Z]+',' ',' '.join(texts))))}
    d.plt.close(fig)
    return result

def main():
    before,after=measure(baseline),measure(current)
    result={'region_pt':[316,218,505,330],
            'counting_rule':'Actual drawing artists in the same lower-right crop. Source glyphs and final output are preserved. Candidate/intermediate vectors are conceptual glyphs, not their grid cells. Nodes include Mix/addition but exclude source graph nodes. Ordinary topology edges are not arrows. All arrow objects, including source-glyph internal arrows, are counted.',
            'Final Patch':before,'V3.3':after,
            'all_arrow_reduction_percent':round(100*(before['all_arrows']-after['all_arrows'])/before['all_arrows'],1)}
    (root/'qa/refinement_density_comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    labels=[('Candidate vectors','independent_candidate_vectors'),('Other intermediate vectors','other_intermediate_vectors'),('Computation nodes (incl. addition)','independent_computation_nodes_including_addition'),('Functional module boxes','functional_module_boxes'),('Target-state labels','target_state_labels'),('Repeated copies beyond the first','duplicate_target_state_labels'),('Feature arrows','feature_arrows'),('Condition arrows','conditioning_arrows'),('Total arrows','all_arrows'),('Arrow segments','arrow_segments'),('Arrow length (pt)','total_arrow_length_pt'),('Text objects','text_objects')]
    lines=['# Late-refinement structure comparison','','Counts are restricted to the same lower-right region; see JSON for the counting convention.','','| Object | Final Patch | V3.3 |','|---|---:|---:|']
    lines += [f'| {name} | {before[key]} | {after[key]} |' for name,key in labels]
    lines+=['',f"Rendered arrows decreased by {result['all_arrow_reduction_percent']}%. This measures drawing complexity, not removed model computations.",'']
    (root/'qa/refinement_density_comparison.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
