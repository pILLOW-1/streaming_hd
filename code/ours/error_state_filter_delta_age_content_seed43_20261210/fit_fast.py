"""Use the validated free-running inference kernel for VAL on eligible new fits only."""
import hashlib
import json
import os
import sys
from pathlib import Path
from types import MethodType

from train import HERE, PARENT, main


def install_val_backend():
    from eval_fast import predict_batch_events
    import state_model
    sys.path.insert(1, str(PARENT))
    import worker

    ref_predict = worker.predict

    def predict(net, inputs, part):
        if part != "val":
            return ref_predict(net, inputs, part)
        def fast(self, e, lengths, diagnostics=False):
            return predict_batch_events(self, e, lengths, diagnostics, require_triton=True)
        net.forward_batch_events = MethodType(fast, net)
        try:
            return ref_predict(net, inputs, part)
        finally:
            del net.forward_batch_events

    worker.predict = predict


if __name__ == "__main__":
    root = Path('/workspace/qwen_relation/results') / HERE.name
    slot = int(os.environ['DELTA_WORKER_SLOT'])
    gate = root/'reports'/f'FAST_GATE_{slot}.json'
    receipt = json.loads(gate.read_text())
    assert receipt['strict_cuda_path'] and receipt['host'] == os.environ['HOSTNAME']
    domain, layer, arm = sys.argv[1:4]
    leaf = root/domain/arm/f'layer_{int(layer):02d}'
    leaf.mkdir(parents=True, exist_ok=True)
    marker = leaf/'VALIDATION_BACKEND.json'
    pins = {f: hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ('fit_fast.py','eval_fast.py','train.py','state_model.py')}
    if marker.exists():
        assert json.loads(marker.read_text())['code'] == pins
    else:
        assert not (leaf/'resume.pt').exists()
        marker.write_text(json.dumps(dict(code=pins, gate=gate.name, gate_sha256=hashlib.sha256(gate.read_bytes()).hexdigest(),
                                          train='unchanged', val='triton', test='reference')))
    install_val_backend()
    sys.exit(main())
