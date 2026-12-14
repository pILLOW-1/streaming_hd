"""Render accepted current-step event-head results from RunPod and the Cetus extension."""
import json
import os
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
WORKSPACE = next(p for p in SOURCE.parents if (p / 'MEMORY.md').is_file())
ROOT = WORKSPACE / 'experiments/simple_streaming_framework_exploration/readout' / SOURCE.name
ARM = 'E3'
LABEL = 'Error-state filter (two timescales; stop-gradient; trajectory batch; weight decay 1e-2)'
CONTROL_ID = 'error_state_filter_current_step_wd1e2_seed43_20261209'
CONTROL_ARM = 'CurrentStepFilterWD1e2'
CONTROL_LABEL = 'Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2)'
DOMAINS = ('Logic', 'Factuality', 'Science')
RUNPOD_DOMAINS = ('Logic', 'Factuality', 'Science')
CETUS_DOMAINS = ()
EXTENSION = 'extensions/cetus_math_multihop_20261208/result'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verified(path, arm):
    r = read(path)
    assert r['status'] == 'INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED' and r['configuration'] == arm
    assert r['model'] == 'qwen3_8_27b' and r['split_seed'] == 43 and r['training_seed'] == 42
    assert r['domain'] in DOMAINS and 1 <= r['selection']['layer'] <= 64
    assert all(r['checks'][k] for k in ('all64_saved_VAL_recomputed', 'ids_labels_coverage'))
    assert r['checks']['TEST_model_replays'] == 0
    return r


def load_controls(root):
    folder = root.parent / CONTROL_ID
    controls = {}
    for d in DOMAINS:
        path = (folder / EXTENSION / f'{d}.json' if d in CETUS_DOMAINS
                else folder / 'result' / f'{d}.{CONTROL_ARM}.json')
        if path.is_file():
            controls[d] = verified(path, CONTROL_ARM)
            assert controls[d]['domain'] == d
    return controls


def comparable(new, old):
    return (old is not None and new['split_sha256'] == old['split_sha256']
            and new['positions'] == old['positions']
            and all(new['decomposition'][level][k] == old['decomposition'][level][k]
                    for level in ('step', 'prefix')
                    for k in ('n_positive', 'n_negative_pre', 'n_negative_post')))


def percent(value):
    return '' if value is None else f'{100 * value:.2f}'


def difference(value, baseline):
    if value is None or baseline is None:
        return ''
    points = round(100 * (value - baseline), 2)
    return f'{points:+.2f}' if points else '0.00'



def render():
    ref=load_controls(ROOT)
    assert len(ref)==3
    data={'E0':ref}
    cells={}
    for arm in ('E1','E2','E3'):
        data[arm]={}
        for d in DOMAINS:
            k=d+'.'+arm
            path=ROOT/'result'/(k+'.json')
            if not path.is_file():continue
            x=verified(path,arm)
            assert x['domain']==d and comparable(x,ref[d])
            assert all(v is True for k1,v in x['checks'].items() if k1 not in ('TEST_model_replays','additional_model_replay_requirement'))
            a=x['selection']['alpha']
            assert 0<=a<=1 and (arm=='E3' or a=={'E1':1,'E2':.5}[arm])
            data[arm][d]=x
            cells[k]=x
    status=f'{len(cells)}/9 independently verified.'
    body=['# Two timescales for recovery on Qwen', '',status,'','E0 is the [archived reference](../../'+CONTROL_ID+'/result/RESULTS.md). E1 slows all re-entry, E2 splits each recovery equally and E3 learns the split. Differences use unrounded AUROC. Each detector has its own joint VAL selection.','']
    for level in ('step','prefix'):
        for metric in ('AUROC','A_pre','A_post'):
            def value(x):
                return 100*(x['metrics'] if metric=='AUROC' else x['decomposition'])[level][metric]
            body.extend(['## '+level.title()+' TEST '+metric+' (%)','','| Configuration | Logic | Fact | Science | Mean |','|---|---:|---:|---:|---:|'])
            for arm,rows in data.items():
                vals=[value(rows[d]) if d in rows else None for d in DOMAINS]
                vals.append(sum(vals)/3 if None not in vals else None)
                body.append('| '+arm+' | '+' | '.join('' if v is None else f'{v:.2f}' for v in vals)+' |')
            for hi,lo in [('E1','E0'),('E2','E0'),('E3','E0'),('E2','E1'),('E3','E1')]:
                vals=[value(data[hi][d])-value(data[lo][d]) if d in data[hi] and d in data[lo] else None for d in DOMAINS]
                vals.append(sum(vals)/3 if None not in vals else None)
                body.append('| '+hi+' minus '+lo+' (pp) | '+' | '.join('' if v is None else f'{v:+.2f}' for v in vals)+' |')
            body.append('')
    body.extend(['## Frozen selections','','| Configuration | Domain | Layer | Epoch | Slow fraction |','|---|---|---:|---:|---:|'])
    for k,x in cells.items():
        s=x['selection']
        body.append(f"| [{x['configuration']}]({k}.json) | {x['domain']} | {s['layer']} | {s['epoch']} | {s['alpha']:.5f} |")
    idx=dict(completed=list(cells),expected_cells=9,status='COMPLETE_INDEPENDENTLY_ACCEPTED' if len(cells)==9 else 'PARTIAL',receipt_paths={k:k+'.json' for k in cells},extra_replay='WAIVED_BY_DIRECT_HUMAN')
    for name,text in [('result/RESULTS.md','\n'.join(body)),('result/index.json',json.dumps(idx,indent=2)),('README.md',(ROOT/'README.md').read_text().split('**Status**')[0]+'**Status** '+status+' [Results](result/RESULTS.md)')]:
        (ROOT/name).write_text(text.rstrip()+'\n',encoding='utf8')
    return cells,idx
