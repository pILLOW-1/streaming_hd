"""Exercise both RunPod storage layouts against small synthetic BF16 files."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import sampled_tokens as sample


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj))


def run(pooling,reference):
    sys.path.insert(0,str(reference))
    spec=importlib.util.spec_from_file_location("legacy_pool_synthetic",pooling)
    ref_pool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_pool)
    torch.set_num_threads(1)
    width=5120
    rng=np.random.default_rng(33)
    # Keep the hash-named cache fixture within Windows' default path limit.
    with tempfile.TemporaryDirectory(dir=Path.cwd() if sys.platform == "win32" else None) as tmp:
        root=Path(tmp)
        data_root=root/"native"
        base=root/"legacy"
        (base/"a2_original").mkdir(parents=True)
        (base/"a2_original/pooling.py").write_bytes(pooling.read_bytes())
        rows=[]
        arrays={}
        spans=[[11,13],[13,15],[16,24]]
        for sid,part in (("a","val"),("b","test"),("c","train")):
            rows.append(dict(sample_id=sid,split=part,old_split="train",retained_original_step_ids=[0,2],
                             origin=11,all_spans=spans,native_input_SHA256=sid+"-native"))
            # Poison the held-out file so any use in projection/pooling fails.
            values=np.full((13,width),np.nan,np.float32) if part=="test" else rng.normal(size=(13,width)).astype(np.float32)
            arrays[sid]=torch.from_numpy(values).bfloat16().view(torch.uint16).numpy()
        write(base/"SPLIT.json",dict(domains={d:dict(records=rows) for d in ("Logic","Science")}))
        write(base/"config.json",dict(split_sha256=sample.file_sha(base/"SPLIT.json")))
        def dataset(domain,part):
            assert part in ("train","val")
            selected=[r for r in rows if r["split"]==part]
            return SimpleNamespace(records=selected,keys=[f"{r['sample_id']}:{j}" for r in selected for j in (0,2)])
        checkpoint=root/"best.pt"
        torch.manual_seed(2)
        heads={}
        for h in ("step","recovery","reentry"):
            heads[h+".weight"]=torch.randn(1,width)
            heads[h+".bias"]=torch.randn(1)
        torch.save(heads,checkpoint)
        ref=SimpleNamespace(m=SimpleNamespace(rd=read,Dataset=dataset,sha=sample.file_sha),BASE=base,HERE=base,
                            pools=ref_pool.pools,cached_history=lambda *a:None)
        legacy=data_root/"Logic/train"
        index=data_root/"indexes/qwen_c18_frozen_history_20261114/Logic.train.json"
        write(index,dict(full_sha="full",rows=[dict(sample_id=s,origin=11,token_sha=s,step_token_spans=spans) for s in "bac"]))
        chunk_path=legacy/"layer_01/reasoning_answer.bf16.npy"
        chunk_path.parent.mkdir(parents=True)
        np.save(chunk_path,np.concatenate([arrays[s] for s in "cba"]))
        offsets=[dict(sample_id=s,offset=i*13,spans=[[11,24]],token_SHA256=s) for i,s in enumerate("cba")]
        write(legacy/"TOKEN_OFFSETS.json",offsets)
        rev="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
        write(legacy/"TOKEN_WRITE_RECEIPT.json",dict(full_native_SHA256="full",domain="Logic",split="train",tokens=39,
            model_revision=rev,tokenizer_revision=rev,width=width,dtype="bfloat16_bits",rows=3,
            files={"layer_01/reasoning_answer.bf16.npy":dict(bytes=chunk_path.stat().st_size,layer=1)}))
        before=sample.physical_layout
        layout=lambda ref,d,p,plan:before(ref,d,p,plan,volume=data_root)
        sb=root/"science"
        pins=[]
        signatures={}
        for sid in "abc":
            if sid=="b":
                continue  # Its metadata and source do not even exist on this fixture.
            output=sb/(sid+".npy")
            output.parent.mkdir(exist_ok=True)
            np.save(output,arrays[sid][None])
            stat=output.stat()
            mm=np.load(output,mmap_mode="r")
            sha=sample.file_sha(output)
            signatures[sid]=dict(verified=dict(status="verified",SHA256=sha,signature=[stat.st_size,stat.st_mtime_ns,stat.st_ino]),
                                  data_offset=mm.offset)
            mm._mmap.close()
            pins.append(dict(sample_id=sid,native_input_SHA256=sid+"-native",relative_path=output.name,shape=[1,13,width],SHA256=sha))
        write(sb/"SCIENCE_MANIFEST.json",dict(files=pins))
        write(sb/"COPY_CLOSEOUT.json",dict(status="COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED",destination=str(sb)))
        write(sb/"COPY_ACCEPTANCE.json",dict(verified=True))
        sc=SimpleNamespace(BASE=sb,get_cache=lambda _:signatures)
        with patch.dict(sys.modules,feature_inputs=ref,source_cache=sc), patch.object(sample,"physical_layout",layout):
            results={}
            for domain in ("Logic","Science"):
                args=(domain,1,["train","val"],checkpoint)
                first=sample.TokenInputs(*args,device="cpu",cache_dir=root/"cache")
                with patch.object(sample,"transform_trajectory",side_effect=AssertionError("unneeded native array read")):
                    second=sample.TokenInputs(*args,device="cpu",cache_dir=root/"cache")
                for part in ("train","val"):
                    assert torch.equal(first.rows[part][0],second.rows[part][0])
                    assert first.rows[part][0].shape==(2,10400)
                results[domain]=first
            for part in ("train","val"):
                assert torch.equal(results["Logic"].rows[part][0],results["Science"].rows[part][0])
    print("PASS: Logic physical-order remap, Science per-trajectory layer addressing, "
          "identical packed channels, cached reload without raw decoding, held-out exclusion")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    root=Path(__file__).resolve().parents[3]/"workspaces/streaming_hd/ours"
    p.add_argument("--pooling",type=Path,default=root/"history_current_query_seed43_20261203/a2_original/pooling.py")
    p.add_argument("--reference",type=Path,default=root/"error_state_filter_simple_events_seed43_20261208")
    args=p.parse_args()
    run(args.pooling,args.reference)
