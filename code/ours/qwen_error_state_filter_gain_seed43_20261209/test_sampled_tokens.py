"""Synthetic equivalence checks for native half-open token spans."""
import importlib.util
import argparse
from pathlib import Path
import hashlib
import json
import tempfile
from types import SimpleNamespace
import numpy as np
import torch
from sampled_tokens import as_float, file_sha, make_projection, pack_rows, physical_layout, quantile_offsets, transform_trajectory


def check_layout():
    with tempfile.TemporaryDirectory() as tmp:
        volume=Path(tmp)
        root=volume/"Logic/train"
        indexes=volume/"indexes/qwen_c18_frozen_history_20261114"
        root.mkdir(parents=True)
        indexes.mkdir(parents=True)
        def write(path,obj):
            path.write_text(json.dumps(obj))
        def read(path):
            return json.loads(path.read_text())
        ordered=[("b",13),("a",2)]
        native=[dict(sample_id=s, origin=9,token_sha=s,step_token_spans=[[9,11],[11,12],[13,15]]) for s,_ in ordered]
        write(indexes/"Logic.train.json",dict(full_sha="full",rows=native))
        offsets=[dict(sample_id=s,offset=o,spans=[[9,15]],token_SHA256=s) for s,o in ordered]
        write(root/"TOKEN_OFFSETS.json",offsets)
        revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
        write(root/"TOKEN_WRITE_RECEIPT.json",dict(full_native_SHA256="full",domain="Logic",split="train",
            width=5120,dtype="bfloat16_bits",model_revision=revision,tokenizer_revision=revision,
            offsets_SHA256=file_sha(root/"TOKEN_OFFSETS.json"),rows=2))
        # The split is intentionally missing every label. Only IDs and original
        # physical offsets may take part in reconstruction of the readout cache.
        plan=[dict(old_split="train",sample_id="a",retained_original_step_ids=[0,2]),
              dict(old_split="train",sample_id="b",retained_original_step_ids=[1])]
        old=physical_layout(SimpleNamespace(m=SimpleNamespace(rd=read)),"Logic","train",plan,volume)
        assert list(old.starts)==[0,1,2,3,4]
        assert [item[1] for item in old.history]==["a","b"]
        assert [item[4] for item in old.history]==[slice(0,3),slice(3,5)]
        assert old.pins["positions"]==hashlib.sha256(json.dumps(["b:1","a:0","a:2"]).encode()).hexdigest()

def main(pool_file):
    torch.set_num_threads(1)
    check_layout()
    rng = np.random.default_rng(123)
    spec = importlib.util.spec_from_file_location("ref_pool",pool_file)
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    for n in range(1,100):
        ids = quantile_offsets(n)
        assert ids[0] == 0 and ids[-1] == n-1 and len(set(ids)) == min(8,n)
    for width in (17,5120):
        x = rng.standard_normal((96,width),dtype=np.float32)
        raw = torch.from_numpy(x).to(torch.bfloat16).view(torch.uint16).numpy()
        position = 13
        spans = [(13,14),(16,20),(24,34),(53,99)]
        full = as_float(raw)
        net = {f"{h}.weight":torch.randn(1,width) for h in ("step","recovery","reentry")}
        net.update({f"{h}.bias":torch.randn(1) for h in ("step","recovery","reentry")})
        proj = make_projection(net,2)
        expected = pool.pools(full,spans,position,("step_exp",))["step_exp"]
        dense = transform_trajectory(raw,spans,position,proj,pool.pools)
        sparse = transform_trajectory(raw,spans,position,proj,None,pooled=expected)
        assert np.array_equal(expected,dense["pooled"])
        for k in dense:
            assert np.array_equal(dense[k],sparse[k])
        packed = pack_rows(dense,"cpu").numpy()
        assert packed.shape == (len(spans),2*width+8*19+8)
        for i,(a,b) in enumerate(spans):
            count = min(b-a,8)
            assert np.array_equal(packed[i,width:2*width],full[b-1-position])
            assert np.array_equal(dense["valid"][i],np.arange(8)<count)
            assert np.count_nonzero(dense["sampled"][i,count:]) == 0
            isolated = full[a-position+quantile_offsets(b-a)]
            reference = torch.nn.functional.linear(torch.from_numpy(isolated),*proj).numpy()
            np.testing.assert_allclose(dense["sampled"][i,:count],reference,rtol=1e-4,atol=8e-5)
        mutated = raw.copy()
        mutated[1:3] ^= 0x0010
        mutated[86:] ^= 0x1000
        after = transform_trajectory(mutated,spans,position,proj,pool.pools)
        assert all(np.array_equal(dense[k],after[k]) for k in dense)
    print("PASS: identical original pools, exact endpoints, distinct quantile tokens, "
          "padded masks, raw/cached equivalence, excluded steps, future isolation, widths 17/5120")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pooling",type=Path,default=Path(__file__).resolve().parents[3]/"workspaces/streaming_hd/ours/history_current_query_seed43_20261203/a2_original/pooling.py")
    main(p.parse_args().pooling)
