from pathlib import Path
import json
S=Path(__file__).resolve().parent;W=next(p for p in S.parents if(p/'MEMORY.md').exists());E=W/'experiments/simple_streaming_framework_exploration/readout'/S.name;R=E/'result';arm='PreviousStateTrajectoryBatch'
cells={p.stem:json.loads(p.read_text())for p in R.glob('*.'+arm+'.json')}
assert all(v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED'for v in cells.values())
controls={'Math':[79.85,61.61],'Science':[85.35,75.82],'Logic':[91.19,84.88],'Multi-hop':[93.52,90.49],'Factuality':[90.36,89.77]}
text='# Previous-state conditioned Simple Streaming: trajectory batches\n\nOnly the sampler changes. Preserve raw fixed-exponential pools, all original steps in the causal rollout, detached own previous Prefix, original heads and CE3. Shuffle complete trajectories, accumulate at least256 retained positions per batch, permit overflow, and refresh each batch trajectory once per optimizer update.\n'
for i,level in enumerate(['step','prefix']):
 text+='\n## '+level.title()+' TEST AUROC (%)\n\n| Configuration | Math | Science | Logic | Multi-hop | Fact |\n|---|---:|---:|---:|---:|---:|\n'
 text+='| Simple Streaming (previous-state conditioned) | '+' | '.join(f'{controls[d][i]:.2f}'for d in controls)+' |\n'
 text+='| Simple Streaming (previous-state conditioned; trajectory batch) | '+' | '.join(f"{cells[d+'.'+arm]['metrics'][level]['AUROC']*100:.2f}"if d+'.'+arm in cells else''for d in controls)+' |\n'
text+='\n## Selected model and decomposition\n\n| Domain | Layer | Epoch | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |\n|---|---:|---:|---:|---:|---:|---:|\n'
for v in cells.values():
 text+='| '+v['domain']+' | '+str(v['selection']['layer'])+' | '+str(v['selection']['epoch'])+' | '+' | '.join(f"{v['decomposition'][l][k]*100:.2f}"for l in ['step','prefix']for k in ['A_pre','A_post'])+' |\n'
text+='\n## Selection and evaluation\n\nEach domain independently searches64 layers. Adam lr0.001,weight decay0.0001,seed42,max100 epochs,patience10. Joint VAL mean AUROC,mean AP,lower marginal BCE selects the model. Frozen TEST runs once per domain; all64 saved VAL predictions and selected TEST predictions receive independent metric/ID/label/coverage/hash checks. Additional independent model replay is WAIVED by direct human instruction. Reference values are published rounded TEST AUROC from the structure summary, reused without refitting. One-seed comparison; batch/update counts change together and no mechanism is established.\n'
(R/'RESULTS.md').write_text(text,encoding='utf-8');status='COMPLETE_INDEPENDENTLY_ACCEPTED'if len(cells)==3 else'PARTIAL_INDEPENDENTLY_ACCEPTED';(R/'index.json').write_text(json.dumps(dict(status=status,completed=sorted(cells),expected_cells=3),indent=2)+'\n')
p=E/'README.md';t=p.read_text().split('\n## Verified results')[0];p.write_text(t+'\n## Verified results\n\n[Results](result/RESULTS.md). Status: '+status+'.\n',encoding='utf-8');print(json.dumps(dict(status=status,completed=sorted(cells))))
