"""Numerical gate for the actual resumed Prefix update on synthetic data only."""
import worker as w
import torch,numpy as np,random,json,copy
from pathlib import Path

def main():
 real_root=w.ROOT;real_here=w.HERE
 work=real_root/'control/round2/synthetic_continuation';work.mkdir(parents=True,exist_ok=False)
 w.ROOT=work;w.HERE=work;(work/'SPLIT.json').write_text('{}')
 w.m.setup=lambda:None
 torch.manual_seed(42);torch.cuda.manual_seed_all(42);random.seed(42);np.random.seed(42)
 x=torch.nn.functional.normalize(torch.randn(70,5120,device='cuda'),dim=1)
 vx=x[:19].clone();local=x.clone();y=torch.tensor([i%2 for i in range(70)],device='cuda',dtype=torch.float32);vy=np.array([i%2 for i in range(19)])
 def rows(d,p):return [dict(sample_id=str(i),retained_original_step_ids=[0],prefix_hallucination=[i%2],step_hallucination=[i%2])for i in range(70 if p=='train'else 19)]
 w.rows=rows;w.tensor=lambda d,p,l,k:x if p=='train'else vx
 base=work/'Science/step';base.mkdir(parents=True)
 teacher=torch.nn.Linear(5120,1,device='cuda');torch.save(teacher.state_dict(),base/'teacher.pt');w.save(base/'FROZEN.json',dict(path='teacher.pt',layer=51,checkpoint_sha256=w.sha(base/'teacher.pt')))
 net=torch.nn.Linear(5120,1,device='cuda');opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
 out=work/'Science/prefix/layer_1';out.mkdir(parents=True);candidates=[];best=None
 for epoch in range(1,21):
  order=list(range(70));random.shuffle(order)
  for begin in range(0,70,64):
   ix=torch.tensor(order[begin:begin+64],device='cuda')
   with torch.no_grad():alarm=torch.sigmoid(teacher(local[ix])).flatten()
   opt.zero_grad();loss=w.stream.objectives(net(x[ix]).flatten(),y[ix],alarm,[1]*len(ix));loss.backward();opt.step()
   if epoch==3 and begin==0:
    torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),native_function='fit_prefix',layer=1,epoch=epoch,trajectory_order=order,next_batch_begin=64,candidates=copy.deepcopy(candidates),stage='PREFIX_ADAMW_BATCH_COMPLETE'),out/'full_state.pt')
  scores=w.stream.probabilities(net,vx);v=w.stream.metrics(vy,scores,.5);rank=(v['AUROC'],v['AP']);name=f'prefix_layer_1_epoch_{epoch}.pt'
  if epoch<=2:
   torch.save(net.state_dict(),out/name)
   if best is None or rank>best:best=rank;np.savez_compressed(out/'selected_val.npz',position_id=w.keys(rows('', 'val')),y=vy,scores=scores)
  candidates.append(dict(layer=1,weight=epoch,AUROC=v['AUROC'],AP=v['AP'],path=name))
 expected={k:v.detach().clone()for k,v in net.state_dict().items()};rng=random.getstate();w.stopped=lambda:False
 w.resume_prefix('Science',1,out)
 actual=torch.load(out/'full_state.pt',weights_only=False)
 assert all(torch.equal(expected[k].cpu(),v.cpu())for k,v in actual['model'].items())
 assert random.getstate()==rng
 observed=json.loads((out/'observed_candidates.json').read_text());assert observed==candidates
 w.save(real_root/'reports/ROUND2_CONTINUATION_GATE.json',dict(status='PASS',actual_resume_function=True,synthetic_only=True,exact_final_parameters=True,exact_python_rng=True,all20_VAL_candidates_equal=True,scientific_TEST_calls=0,worker_SHA256=w.sha(real_here/'worker.py')))
 print('SYNTHETIC_CONTINUATION_PASS',flush=True)

if __name__=='__main__':main()

