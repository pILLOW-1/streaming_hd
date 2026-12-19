"""Match five frozen BF16 banks by original sample, retained step and token."""
from feature_inputs import Inputs as Bank
import torch,shutil,time
class Inputs:
    def __init__(self,domain,layer,parts):
        self.layers=[]; self.rows={};self.proof=[]
        print('CAPACITY',torch.cuda.mem_get_info(),shutil.disk_usage('/tmp'),flush=True)
        for l in range(layer-2,layer+3):
            b=Bank(domain,l,parts)
            self.layers.append(b)
            self.proof.append(dict(layer=l,proof=b.proof))
            print('BANK',l,b.bank.shape,flush=True)
        self.data=self.layers[0].data
        for part,data in self.data.items():
            self.rows[part]=[]
            for b in self.layers:
                assert list(b.data[part].keys)==list(data.keys)
                assert len(b.rows[part])==len(data.records)
            for row,group in zip(data.records,zip(*(b.rows[part] for b in self.layers))):
                sizes=group[0][1]
                expect=[row['all_spans'][i][1]-row['all_spans'][i][0] for i in row['retained_original_step_ids']] if domain=='Science' else list(group[0][1])
                assert len(sizes)==len(row['retained_original_step_ids']) and sizes==expect and all(lengths==sizes and len(arr)==sum(sizes) for arr,lengths in group)
                self.rows[part].append(([a for a,_ in group],sizes))
