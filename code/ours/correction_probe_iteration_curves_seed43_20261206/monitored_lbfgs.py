"""Instrument pinned native LBFGS after accepted updates, never line-search trials."""
import ast,hashlib,inspect,textwrap,importlib
import torch

def make(reference):
 module=importlib.import_module('torch.optim.lbfgs')
 source=textwrap.dedent(inspect.getsource(torch.optim.LBFGS.step))
 tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef))
 if isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):node.body.pop(0)
 digest=hashlib.sha256(ast.unparse(node).encode()).hexdigest()
 assert digest==reference['step_AST_SHA256'],('Unreviewed native optimizer',torch.__version__,digest)
 original=source
 needle='        state["func_evals"] += ls_func_evals\n'
 assert source.count(needle)==1
 source=source.replace(needle,needle+'''        self._accepted_monitor(state["n_iter"], loss, flat_grad, state, {k: v for k, v in locals().items() if k in ["d", "t", "old_dirs", "old_stps", "ro", "H_diag", "prev_flat_grad", "prev_loss"]})
''')
 conditions=[('if opt_cond:\n        return orig_loss','initial_gradient'),('if gtd > -tolerance_change:\n            break','directional_derivative'),('if n_iter == max_iter:\n            break','max_iter'),('if current_evals >= max_eval:\n            break','max_eval'),('if opt_cond:\n            break','gradient'),('if d.mul(t).abs().max() <= tolerance_change:\n            break','parameter_change'),('if abs(loss - prev_loss) < tolerance_change:\n            break','objective_change')]
 for old,reason in conditions:
  assert old in source,old
  lines=old.splitlines();indent=lines[1][:-len(lines[1].lstrip())]
  source=source.replace(old,lines[0]+'\n'+indent+'self.stop_reason='+repr(reason)+'\n'+lines[1],1)
 namespace=dict(vars(module));exec(compile(source,'<accepted-update-monitored-native-LBFGS>','exec'),namespace)
 class Monitored(torch.optim.LBFGS):pass
 Monitored.step=namespace['step']
 Monitored.reference_AST_SHA256=digest
 Monitored.monitoring_patch_SHA256=hashlib.sha256(source.encode()).hexdigest()
 return Monitored
