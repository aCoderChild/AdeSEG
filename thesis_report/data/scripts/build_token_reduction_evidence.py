"""Reaggregate completed local ToMe controls; never mix with the Base+ cohort.
Run from the AdeSEG root using .venv/bin/python.
"""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'thesis_report/data'
DRIVE = Path('/Users/maianhpham/Library/CloudStorage/GoogleDrive-phammaianh11102005@gmail.com/My Drive/AdeSEG/outputs/experiment')
RUN = DRIVE / '158_soft_mask_aware_tome_polypgen_v1/full'
sources = {}

def read(path):
    raw = path.read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)

summary = read(RUN / 'summary.json')
setup = read(RUN / 'setup.json')
protocol = read(RUN / 'protocol.json')
completion = read(RUN / 'completion.json')
assert completion['passed'] is True
assert hashlib.sha256((RUN / 'protocol.json').read_bytes()).hexdigest() == setup['protocol_sha256']
assert 'hiera_t.yaml' in protocol['model']['configuration']
assert '8 of 16' in protocol['method']['fixed_budget']
records = {}
aggregates = {}
rows = {}
for condition in ['native', 'generic_local_tome']:
    by_seq = {}
    for seq in summary['sequences']:
        metrics = summary['per_sequence'][seq][condition]
        assert metrics['complete'] is True and metrics['parameters_unchanged'] is True
        frames = read(RUN / condition / seq / 'frames.json')
        present = [r for r in frames if r['present']]
        assert len(present) == metrics['present_targets']
        assert abs(mean(r['scores']['dice'] for r in present) - metrics['present_dice']) < 1e-12
        by_seq[seq] = mean(r['scores']['dice'] for r in present)
        for frame in present:
            key = (seq, frame['frame'])
            assert key not in records.get(condition, {})
            records.setdefault(condition, {})[key] = frame['scores']['dice']
            rows.setdefault(key, {'sequence':seq, 'frame':frame['frame']})[condition] = frame['scores']['dice']
    seq_mean = mean(by_seq.values())
    assert abs(seq_mean-summary['equal_sequence_mean_present_dice'][condition]) < 1e-12
    aggregates[condition] = {'sequence_dice':seq_mean,
        'frame_dice':mean(records[condition].values()),
        'present_frames':len(records[condition]), 'sequences':len(by_seq),
        'per_sequence_dice':by_seq}
assert records['native'].keys() == records['generic_local_tome'].keys()
assert len(rows) == 1689
for attempt in ['validation','validation_deterministic','validation_metal']:
    read(DRIVE / '10_efficient_smr_polypgen_mps_v1' / attempt / 'error.json')
efficient_setup = read(DRIVE / '10_efficient_smr_polypgen_mps_v1/validation/setup.json')
evidence = {'scope':'Local PolypGen only. ToMe is a frozen SAM2.1-Tiny memory-attention adaptation, not the encoder baseline from a paper. No new inference.',
    'tome_config':{'checkpoint':protocol['model']['configuration'],
        'checkpoint_sha256':setup['checkpoint_sha256'],
        'device':setup['device'], 'dtype':setup['dtype'],
        'local_window':'4x4', 'merge_count':'8 of 16 spatial keys',
        'insertion':'After native K/V projection and spatial RoPE; pointers preserved',
        'prompt_protocol':'Historical recorded prompt; not the automatic Base+ comparison'},
    'aggregates':aggregates,
    'efficient_sam2':{'status':'Incomplete; no cohort Dice',
        'checkpoint':efficient_setup['config'], 'mode':'SMR only',
        'drop_ratio':efficient_setup['smr_settings']['set_drop_ratio']},
    'algm':{'status':'No completed local PolypGen result found',
        'local_reference':'protocols/TOME_STRATEGY_REVIEW_20261111.md',
        'note':'Source review explicitly records ALGM as not integrated in the fixed-budget study.'},
    'sources_sha256':sources}
for p in [ROOT/'protocols/TOME_STRATEGY_REVIEW_20261111.md', ROOT/'protocols/soft_mask_aware_tome_polypgen_v1.json']:
    sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
(OUT/'token_reduction_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
with (OUT/'local_tome_present_frames.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['sequence','frame','native','generic_local_tome'])
    writer.writeheader()
    writer.writerows(rows[k] for k in sorted(rows,key=lambda k:(int(k[0][3:]),k[1])))
print(json.dumps(aggregates,indent=2))
