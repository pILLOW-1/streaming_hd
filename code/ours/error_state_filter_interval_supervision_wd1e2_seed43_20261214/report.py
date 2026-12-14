"""Render accepted current-step event-head results from RunPod and the Cetus extension."""
import json
import os
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
WORKSPACE = next(p for p in SOURCE.parents if (p / 'MEMORY.md').is_file())
ROOT = WORKSPACE / 'experiments/simple_streaming_framework_exploration/readout' / SOURCE.name
ARM = 'Interval'
LABEL = 'Error-state filter (current-step interval supervision; stop-gradient; trajectory batch; weight decay 1e-2)'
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


def receipt_path(root, domain):
    if domain in CETUS_DOMAINS:
        return root / EXTENSION / f'{domain}.json'
    return root / 'result' / f'{domain}.{ARM}.json'


def accepted_cells(root):
    cells = {}
    for d in DOMAINS:
        path = receipt_path(root, d)
        if not path.is_file():
            continue
        r = verified(path, ARM)
        assert r['domain'] == d
        if d in RUNPOD_DOMAINS or 'val_correction_rho' in r:
            assert r['checks']['all64_saved_VAL_rho_recomputed']
            diag = r['val_correction_rho']
            assert diag['status'] == 'VERIFIED_FROM_SAVED_VAL'
            assert (diag['layer'], diag['epoch']) == (r['selection']['layer'], r['selection']['epoch'])
            assert diag['val_prediction_sha256'] == r['selection']['val_prediction_sha256']
        cells[d] = r
    return cells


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


def table(cells, controls, level):
    lines = [f'## {level.title()} TEST AUROC (%)', '',
             '| Configuration | Logic | Fact | Science |',
             '|---|---:|---:|---:|']
    for label, records in ((CONTROL_LABEL, controls), (LABEL, cells)):
        values = [percent(records[d]['metrics'][level]['AUROC']) if d in records else '' for d in DOMAINS]
        lines.append(f"| {label} | {' | '.join(values)} |")
    return '\n'.join(lines)


def write(path, content):
    if path.is_file() and path.read_text(encoding='utf-8') == content:
        return
    tmp = path.with_name(f'{path.name}.{os.getpid()}.pending')
    tmp.write_text(content, encoding='utf-8')
    tmp.replace(path)


def render_readme(text, status, cells, controls):
    prefix = text.split('\n## Step TEST AUROC (%)', 1)[0]
    prefix, count = re.subn(r'^(?:Status:|\*\*Status\*\*)[^\n]*', '**Status** ' + status + ' [Results](result/RESULTS.md)', prefix, flags=re.M)
    assert count == 1
    return prefix.rstrip() + '\n\n' + '\n\n'.join(table(cells, controls, level) for level in ('step', 'prefix')) + '\n'


def result_texts(root, readme_text, cells):
    count = len(cells)
    state = {0:'PENDING', len(RUNPOD_DOMAINS):'COMPLETE_INDEPENDENTLY_ACCEPTED'}.get(count, 'PARTIAL_INDEPENDENTLY_ACCEPTED')
    index = dict(status=state, completed=[f'{d}.{ARM}' for d in sorted(cells)], expected_cells=len(RUNPOD_DOMAINS),
                 receipt_paths={d:receipt_path(root,d).relative_to(root).as_posix() for d in sorted(cells)},
                 extra_replay='WAIVED_BY_DIRECT_HUMAN')
    controls = load_controls(root)
    tables = '\n\n'.join(table(cells, controls, level) for level in ('step', 'prefix'))
    status = f'{count} of {len(RUNPOD_DOMAINS)} requested domains independently verified.'
    body = ['# Current-step interval supervision at WD 0.01', '', status, '', tables, '',
            f'Both arms use fixed within-step exponential pooling, retained-step history and marginal BCE. Both use Adam weight decay 0.01. Interval adds multi-step transition supervision on TRAIN only. '
            f'[Control results](../../{CONTROL_ID}/result/RESULTS.md)', '',
            '## Change from the current-step filter', '',
            'Differences are percentage points, computed before rounding for matching split identities and position counts. TEST Prefix A_post uses all Prefix positives and negatives following an earlier positive Prefix.', '',
            '| Domain | Selected layer / epoch | Δ Step TEST | Δ Prefix TEST | Control Prefix A_post | Interval Prefix A_post | Δ Prefix A_post |',
            '|---|---:|---:|---:|---:|---:|---:|']
    diag_rows = []
    missing = []
    for d in DOMAINS:
        if d not in cells:
            continue
        r = cells[d]
        old = controls.get(d)
        matched = comparable(r, old)
        dscore = [difference(r['metrics'][level]['AUROC'], old['metrics'][level]['AUROC'] if matched else None)
                  for level in ('step', 'prefix')]
        a, b = r['decomposition']['prefix']['A_post'], old['decomposition']['prefix']['A_post'] if matched else None
        href = ('../' + str(Path(EXTENSION).as_posix()) + f'/{d}.json'
                if d in CETUS_DOMAINS else f'{d}.{ARM}.json')
        link = f"[{d}]({href})"
        select = r['selection']
        fields = [link, f"{select['layer']} / {select['epoch']}", *dscore, percent(b), percent(a), difference(a, b)]
        body.append('| ' + ' | '.join(fields) + ' |')
        if 'val_correction_rho' not in r:
            continue
        new_diag = r['val_correction_rho']
        reference = r.get('control_val_correction_rho', {'status':'NOT_SAVED'})
        if reference['status'] == 'VERIFIED_FROM_SAVED_VAL':
            assert all(new_diag[k] == reference[k] for k in ('n_correction', 'n_continuation'))
            old_auc = reference['AUROC'] if matched else None
        else:
            assert reference['status'] in ('NOT_SAVED', 'CONTROL_SELECTED_VAL_ARCHIVE_UNAVAILABLE',
                                           'CONTROL_FROZEN_ARCHIVE_UNAVAILABLE')
            old_auc = None
            missing.append(f"{d} ({reference['status']})")
        a = new_diag['AUROC']
        fields = [link, str(new_diag['n_correction']), str(new_diag['n_continuation']),
                  percent(old_auc), percent(a), difference(a, old_auc)]
        diag_rows.append('| ' + ' | '.join(fields) + ' |')
    body.extend(['', '## VAL correction AUROC from the selected checkpoint', '',
                 'interval supervision uses the unscaled correction head rho. The WD control uses rho. Eligible positions have previous original-step Prefix = 1 and current Step = 0. Current Prefix = 0 identifies a correction.', '',
                 '| Domain | Corrections | Continuations | Control rho AUROC | interval supervision rho AUROC | Δ rho AUROC |',
                 '|---|---:|---:|---:|---:|---:|', *diag_rows])
    if missing:
        body.extend(['', 'Control VAL correction scores were unavailable in the saved archives for ' + ', '.join(missing) + '.'])
    for level in ('step','prefix'):
        body.extend(['', '## '+level.title()+' decomposition on TEST','','| Domain | WD pre | interval supervision pre | Delta pre | WD post | interval supervision post | Delta post |','|---|---:|---:|---:|---:|---:|---:|'])
        for d in RUNPOD_DOMAINS:
            if d not in cells:continue
            assert comparable(cells[d],controls[d])
            pairs=[]
            for k in ('A_pre','A_post'):
                left=controls[d]['decomposition'][level][k]
                right=cells[d]['decomposition'][level][k]
                pairs.extend([percent(left),percent(right),difference(right,left)])
            body.append('| '+d+' | '+' | '.join(pairs)+' |')
    body.extend(['','## VAL retention at threshold 0.5','','Count wrong positions after a prior correct prediction in the same gold Prefix run (lost) and wrong positions without a correct prediction yet. Counts start at the first positive. Layers and epochs may differ.','','| Domain | WD lost | interval supervision lost | WD no hit yet | interval supervision no hit yet | WD post | interval supervision post |','|---|---:|---:|---:|---:|---:|---:|'])
    for d,r in cells.items():
        ctrl=read(ROOT.parent/'oracle_keep_val_seed43_20261214/result'/('wd_'+d+'.json'))
        assert ctrl['sha']==controls[d]['selection']['val_prediction_sha256']
        n,b,l=ctrl['counts']['post']
        m,h,k=r['val_retention']['post']
        assert n==m
        body.append(f"| {d} | {l} | {k} | {b-l} | {h-k} | {100*ctrl['scores']['raw'][2]:.2f} | {100*r['val_retention']['A_post']:.2f} |")
    path=root/'runtime/VAL_INTERVAL_D.json'
    if path.exists():
        diagnostic=read(path)
        body.extend(['','## Sensitivity to the starting state on VAL','','For intervals beginning at or after the first positive retained Prefix, hold subsequent observations fixed. Report the mean absolute product of (1-q)(1-rho-eta) across the interval, as a percentage. This equals the mean absolute difference in end probabilities from U and R. Each available interval has equal weight within a length. This diagnostic did not affect selection.','','| Domain | 1 | 2 | 4 | 8 | 16 | 32 |','|---|---:|---:|---:|---:|---:|---:|'])
        for d in DOMAINS:
            if d not in cells or d not in diagnostic:continue
            v=diagnostic[d]
            assert v['val_sha']==cells[d]['selection']['val_prediction_sha256']
            body.append('| '+d+' | '+' | '.join(format(v['stats'][str(k)][1]*100,'.3f') for k in [1,2,4,8,16,32])+' |')
        index['VAL_start_state_sensitivity']=diagnostic
    body.extend(['', 'Each domain selects one checkpoint across 64 layers by mean VAL AUROC, mean AP and lower marginal BCE. Each selected checkpoint is evaluated on TEST once.', ''])
    return {
        'README.md': render_readme(readme_text, status, cells, controls),
        'result/RESULTS.md': '\n'.join(body),
        'result/index.json': json.dumps(index, indent=2) + '\n',
    }


def render():
    cells = accepted_cells(ROOT)
    contents = result_texts(ROOT, (ROOT / 'README.md').read_text(encoding='utf-8'), cells)
    (ROOT / 'result').mkdir(exist_ok=True)
    for name, content in contents.items():
        write(ROOT / name, content)
    return cells, json.loads(contents['result/index.json'])


if __name__ == '__main__':
    print(json.dumps(render()[1]))
