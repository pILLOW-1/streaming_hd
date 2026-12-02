"""Independent CPU formula, causality and unchanged Step pooling checks; no model inference."""
from pathlib import Path
import importlib.util,json,hashlib,ast
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('native_pool',HERE/'native_reference/a2_original/pooling.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
rng=np.random.default_rng(42);values=rng.normal(size=(45,17)).astype(np.float32);bits=values.view(np.uint32)>>16;values=(bits<<16).view(np.float32)
origin=37;spans=[(37,40),(42,48),(48,55),(60,70)]
new=p.pools(values,spans,origin,('step_exp','global_mean'));old=p.pools(values,spans,origin,('step_exp','prefix_exp'))
assert np.array_equal(new['step_exp'],old['step_exp'])
expected=np.stack([values[:b-origin].mean(axis=0,dtype=np.float64).astype(np.float32) for a,b in spans]);assert np.array_equal(new['global_mean'],expected)
step_mean=(np.cumsum(new['step_exp'],axis=0,dtype=np.float64)/np.arange(1,len(spans)+1)[:,None]).astype(np.float32)
expected_steps=np.stack([new['step_exp'][:i+1].mean(axis=0,dtype=np.float64).astype(np.float32) for i in range(len(spans))]);assert np.array_equal(step_mean,expected_steps)
assert np.array_equal(step_mean[0],new['step_exp'][0]) and not np.allclose(step_mean,new['global_mean'])
altered=values.copy();altered[spans[1][1]-origin:]+=100
causal=p.pools(altered,spans,origin,('step_exp','global_mean'))
assert np.array_equal(causal['step_exp'][:2],new['step_exp'][:2]) and np.array_equal(causal['global_mean'][:2],new['global_mean'][:2])
causal_steps=(np.cumsum(causal['step_exp'],axis=0,dtype=np.float64)/np.arange(1,len(spans)+1)[:,None]).astype(np.float32);assert np.array_equal(causal_steps[:2],step_mean[:2])
retained=[0,2,3];retained_pool=p.pools(values,[spans[i] for i in retained],origin,('global_mean',))['global_mean'];assert np.array_equal(retained_pool,expected[retained])
wrong_retained_mean=(np.cumsum(new['step_exp'][retained],axis=0,dtype=np.float64)/np.arange(1,len(retained)+1)[:,None]).astype(np.float32);assert not np.allclose(step_mean[retained][1:],wrong_retained_mean[1:]),'Intermediate original Steps must contribute'
worker=ast.parse((HERE/'worker.py').read_text());names={n.name:n for n in worker.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
assert all(n in names for n in ['Heads','fit','finalize','causal_gate','layer_cache','fit_pair'])
assert 'aux_loss' not in names
source=ROOT.parents[1]/'structure/previous_state_conditioned_seed43_20261130/code/worker.py'
if source.exists():
    oldnodes={n.name:n for n in ast.parse(source.read_text()).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    for name in ['Heads','causal_gate','predict','finalize','gate']:assert ast.dump(names[name])==ast.dump(oldnodes[name]),name
report=dict(status='PASS',formula_token_mean=True,formula_all_original_step_mean=True,token_vs_step_weighting_distinct=True,includes_current_step=True,includes_unsupervised_intermediate_original_steps=True,Step_pooling_bitwise_unchanged=True,causal_future_perturbation_unchanged=True,retained_endpoint_consistency=True,no_auxiliary_loss=True,no_detector_inference=True,worker_SHA256=hashlib.sha256((HERE/'worker.py').read_bytes()).hexdigest(),pooling_SHA256=hashlib.sha256((HERE/'native_reference/a2_original/pooling.py').read_bytes()).hexdigest())
(ROOT/'runtime').mkdir(exist_ok=True);(ROOT/'runtime/POOLING_GATE.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
