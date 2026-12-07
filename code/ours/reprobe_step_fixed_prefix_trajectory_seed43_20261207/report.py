from pathlib import Path
import json
S=Path(__file__).resolve().parent;W=next(p for p in S.parents if(p/'MEMORY.md').exists());E=W/'experiments/simple_streaming_framework_exploration/readout'/S.name;R=E/'result';arm='ReProbeStepFixedPrefixTrajectory'
cells={p.stem:json.loads(p.read_text(encoding='utf-8'))for p in R.glob('*.'+arm+'.json')}
assert all(v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED'for v in cells.values())
controls={'Math':[80.57,65.34],'Science':[85.84,77.67],'Logic':[91.18,85.03],'Multi-hop':[93.77,91.02],'Factuality':[90.11,89.14]}
text='# ReProbe Step with fixed Prefix and trajectory batches\n\nOnly the Step reader changes from fixed exponential to step-local ReProbe512L1H16 with masked mean and MLP. Preserve original raw fixed-exponential Prefix, its initialization,CE3,Adam and complete-trajectory batches. Frozen single LLM layer per candidate; no cross-step probe attention or future tokens.\n'
for i,level in enumerate(['step','prefix']):
 text+='\n## '+level.title()+' TEST AUROC (%)\n\n| Configuration | Math | Science | Logic | Multi-hop | Fact |\n|---|---:|---:|---:|---:|---:|\n'
 text+='| Fixed exponential (trajectory batch) | '+' | '.join(f'{controls[d][i]:.2f}'for d in controls)+' |\n'
 text+='| Simple Streaming (ReProbe Step + fixed Prefix; trajectory batch) | '+' | '.join(f"{cells[d+'.'+arm]['metrics'][level]['AUROC']*100:.2f}"if d+'.'+arm in cells else''for d in controls)+' |\n'
text+='\n## Selected model and decomposition\n\n| Domain | Layer | Epoch | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |\n|---|---:|---:|---:|---:|---:|---:|\n'
for v in cells.values():
 text+='| '+v['domain']+' | '+str(v['selection']['layer'])+' | '+str(v['selection']['epoch'])+' | '+' | '.join(f"{v['decomposition'][l][k]*100:.2f}"for l in ['step','prefix']for k in ['A_pre','A_post'])+' |\n'
text+='\n## Selection and evaluation\n\nEach domain independently searches64 layers. Adam lr0.001,weight decay0.0001,seed42,max100 epochs,patience10. Joint VAL mean AUROC,mean AP,lower marginal BCE selects the model. Frozen TEST runs once per domain; all64 saved VAL predictions and selected TEST predictions receive independent metric/ID/label/coverage/hash checks. Additional independent model replay is WAIVED by direct human instruction. Reference values are published rounded fixed-exponential trajectory-batch TEST AUROC, reused without refitting. One-seed architecture comparison; optimizer-batch membership is preserved. No statistical significance or causal failure mechanism is established.\n'
(R/'RESULTS.md').write_text(text,encoding='utf-8');status='COMPLETE_INDEPENDENTLY_ACCEPTED'if len(cells)==3 else'PARTIAL_INDEPENDENTLY_ACCEPTED';(R/'index.json').write_text(json.dumps(dict(status=status,completed=sorted(cells),expected_cells=3),indent=2)+'\n')
p=E/'README.md';t=p.read_text(encoding='utf-8').split('\n## Verified results')[0];p.write_text(t+'\n## Verified results\n\n[Results](result/RESULTS.md). Status: '+status+'.\n',encoding='utf-8');print(json.dumps(dict(status=status,completed=sorted(cells))))
