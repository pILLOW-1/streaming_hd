import runpod_control as r
from pathlib import Path
import concurrent.futures,json
P=Path(__file__).resolve().parent
REMOTE='/workspace/qwen_relation/results/simple_streaming_full_gradient_seed43_20261130'
def both(code,timeout=45):
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  fs={i:pool.submit(r.python,i,code,timeout) for i in range(2)}
  for i,f in fs.items():
   try:print(json.dumps({'slot':i,'result':f.result()}))
   except Exception as e:print(json.dumps({'slot':i,'error':str(e)}))
