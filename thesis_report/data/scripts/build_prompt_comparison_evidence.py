"""Verify saved prompt comparisons and export exact report evidence; no inference."""
import hashlib
import json
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'thesis_report/data'
DRIVE=Path('/Users/maianhpham/Library/CloudStorage/GoogleDrive-phammaianh11102005@gmail.com/My Drive/AdeSEG/outputs/experiment')
sources={}
def read(relative):
    path=DRIVE/relative
    raw=path.read_bytes(); sources[str(path)]=hashlib.sha256(raw).hexdigest()
    return json.loads(raw)
def verified_result(folder,receipt='completion.json'):
    result=read(folder+'/results.json'); check=read(folder+'/'+receipt)
    assert check['passed'] is True
    assert check['results_sha256']==sources[str(DRIVE/folder/'results.json')]
    return result
video=verified_result('lean_auto_box_only_control_v1/audited_results_attempt01')
prompt=verified_result('constrained_early_prompt_v1/prompt_pilot_attempt01','independent_audit.json')
quality=verified_result('lean_priority_prompt_quality_v1/audit_attempt01')
oracle=verified_result('lean_fixed_box_oracle_diagnostic_v1/audit_attempt01')
present=[r for r in prompt['sequences'] if r['present']]
assert len(present)==16 and len(prompt['sequences'])==21
for key in ['box_only','original_points']:
    assert abs(mean(r['scores'][key]['dice'] for r in present)-prompt['mean_present_dice'][key])<1e-12
summary={k:mean(v[k] for v in video['sequences'].values()) for k in
    ['candidate_historical_dice','combined_historical_dice','lean_gt_prompt_dice','native_gt_prompt_dice']}
assert sum(r['historical_present'] for r in video['sequences'].values())==528
assert abs(summary['candidate_historical_dice']-video['mean_candidate_historical_dice'])<1e-12
assert abs(summary['combined_historical_dice']-video['mean_combined_historical_dice'])<1e-12
oracle_summary={}
for seq in ['seq8','seq11','seq20','seq23']:
    rows=[r for r in oracle['results'] if r['sequence']==seq and r['present']]
    oracle_summary[seq]={'present_frames':len(rows),
        'fixed_box_dice':mean(r['fixed_dice'] for r in rows),
        'oracle_box_dice':mean(r['oracle_dice'] for r in rows)}
evidence={'scope':'Saved local prompt-quality comparisons; no new inference. Initial-frame quality and full-video tracking are distinct endpoints.',
    'initial_frame':{'present_frames':16,'all_prompts':21,
        'mean_dice':{k:prompt['mean_present_dice'][k] for k in ['box_only','original_points']},
        'empty_sequences':[r['sequence'] for r in prompt['sequences'] if not r['present']],
        'per_sequence':prompt['sequences']},
    'tracking':{'sequences':10,'present_frames':528,'mean_dice':summary,'per_sequence':video['sequences'],
        'qualification':'Box-only and early-feature arms are paired with the same automatic box and pooled-anchor setup. Historical ground-truth-mask Lean initialization differs in prompt protocol and memory configuration; descriptive reference, not an isolated prompt effect.'},
    'initial_quality_audit':quality['results'],
    'image_box_diagnostic':{'scope':'Same archived automatic box reused on later images versus a box from each target ground-truth mask. No video propagation; oracle not deployable.',
        'per_sequence':oracle_summary,'per_frame':oracle['results']},
    'sources_sha256':sources}
(OUT/'prompt_comparison_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
print('Verified prompt mean Dice:',evidence['initial_frame']['mean_dice'])
print('Verified tracking mean Dice:',summary)
print('Empty initial frames:',evidence['initial_frame']['empty_sequences'])
print('Oracle diagnostic:',oracle_summary)
