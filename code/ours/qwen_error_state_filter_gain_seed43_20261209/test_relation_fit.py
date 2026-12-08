"""Full-state restart against a continuous fit using synthetic retained trajectories."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
import torch

from fit_relation import digest, fit


def metrics(data, probability):
    stats = {}
    for task, y, p in (("step",data.y,probability[:,0]),("prefix",data.c,probability[:,:2].sum(1))):
        stats.update({task+"_AUROC":roc_auc_score(y,p),task+"_AP":average_precision_score(y,p),
                      task+"_BCE":log_loss(y,np.clip(p,1e-10,1-1e-10),labels=[0,1])})
    for name in ("AUROC","AP","BCE"):
        stats["mean_"+name] = (stats["step_"+name]+stats["prefix_"+name])/2
    return stats


def run(reference):
    sys.path.insert(0, str(reference))
    import relation_model
    from state_model import StateModel as Original
    rng = np.random.default_rng(19)
    partitions, retained = {}, {}
    for part in ("train", "val"):
        rows = []
        unique = []
        blocks = []
        for i in range(5):
            x = rng.normal(size=(4, 12)).astype(np.float32)
            y = np.array([0, 1, 0, 0])
            c = np.array([0, 1, i%2, 0])
            blocks.append(torch.tensor(x))
            rows.append(dict(retained_original_step_ids=[0,1,2,5],step_hallucination=y,prefix_hallucination=c))
            unique += [f"{part}/{i}/{j}" for j in [0,1,2,5]]
        partitions[part] = SimpleNamespace(records=rows,group=[part],keys=np.array(unique),
            y=np.concatenate([r["step_hallucination"] for r in rows]),
            c=np.concatenate([r["prefix_hallucination"] for r in rows]))
        retained[part] = blocks
    fake_inputs = SimpleNamespace(data=partitions,rows=retained,proof={"fixture":"retained_synthetic"})

    def inputs(domain, layer, parts):
        assert parts == ["train","val"]
        return fake_inputs

    def setup():
        torch.set_num_threads(1)
        torch.manual_seed(42)

    train_recipe = SimpleNamespace(setup=setup,atomic_torch=lambda path, data: torch.save(data,path),
        rd=lambda path:json.loads(path.read_text()),
        a2=SimpleNamespace(val_stats=metrics, rank=lambda m:(m["mean_AUROC"],m["mean_AP"],-m["mean_BCE"])))
    fake_loader = SimpleNamespace(BASE=reference,HERE=reference,Inputs=inputs,m=train_recipe)
    # Only Linux-specific process modules and private input loading are replaced.
    # Grouping, recurrence, loss, optimizer, prediction and checkpointing execute.
    stubs = {"feature_inputs":fake_loader}
    if sys.platform == "win32":
        stubs.update(fcntl=SimpleNamespace(), resource=SimpleNamespace())
    spec = importlib.util.spec_from_file_location("reference_worker_synthetic", reference/"worker.py")
    ref = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(ref)
    ref.BATCH = 7
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root/"base"
        source.mkdir()
        setup()
        original = Original(12)
        probs, rho = ref.predict(original, fake_inputs, "val")
        val = partitions["val"]
        ref.snap(source/"val.npz",probability=probs,rho=rho,position_id=val.keys,y=val.y,c=val.c)
        torch.save(original.state_dict(), source/"best.pt")
        prev = dict(arm=ref.ARM,domain="Synthetic",layer=3,metrics=metrics(val,probs),
                    checkpoint_sha256=digest(source/"best.pt"),val_prediction_sha256=digest(source/"val.npz"))
        ref.write(source/"DONE.json",prev)
        def train(leaf, deadline):
            return fit("Synthetic",3,source,leaf,prev,ref,relation_model,torch,"cpu",deadline,
                       {"fixture":"same"}, target_epochs=3,patience=10)
        continuous, restarted = root/"continuous", root/"restart"
        continuous.mkdir()
        restarted.mkdir()
        assert train(continuous,float("inf")) == 0
        # Stop between two minibatches and compare *all* post-resume parameters.
        ticks = iter([0., 0., 0., 0., 100.])
        with patch("fit_relation.time.time", side_effect=lambda:next(ticks,100.)):
            assert train(restarted,50.) == 75
        paused = torch.load(restarted/"resume.pt",weights_only=False)
        assert 0 < paused["cursor"] < 5
        assert train(restarted,float("inf")) == 0
        a, b = [torch.load(p/"resume.pt",weights_only=False) for p in (continuous,restarted)]
        assert a["best"] == b["best"] and a["epoch"] == b["epoch"] == 4
        for name in a["model"]:
            torch.testing.assert_close(a["model"][name], b["model"][name], atol=0, rtol=0)
        with np.load(continuous/"val.npz") as a, np.load(restarted/"val.npz") as b:
            assert all(np.array_equal(a[k], b[k]) for k in a.files)
        assert train(restarted,float("inf")) == 0
        assert digest(source/"best.pt") == prev["checkpoint_sha256"]
        assert digest(source/"val.npz") == prev["val_prediction_sha256"]
    print("PASS synthetic TRAIN/VAL-only fit, epoch-zero archive, interrupted "
          "trajectory-batch restart, selected predictions, completed-fit reuse")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    default = Path(__file__).resolve().parents[3]/"workspaces/streaming_hd/ours/error_state_filter_simple_events_seed43_20261208"
    p.add_argument("--reference",type=Path,default=default)
    run(p.parse_args().reference)
