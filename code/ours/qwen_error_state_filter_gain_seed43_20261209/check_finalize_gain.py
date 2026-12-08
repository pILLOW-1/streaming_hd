"""Exercise freeze, archive recovery and independent audit on synthetic files only."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import finalize_gain as g


def rejects(fn):
    try:
        fn()
    except (KeyError, ValueError, RuntimeError, FileNotFoundError):
        return
    raise AssertionError("Invalid fixture was unexpectedly accepted")


def main(reference):
    sys.path.insert(0,str(reference))
    import state_model,token_model,relation_model
    from combine_token import fused_scores
    torch.manual_seed(43)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        args=SimpleNamespace(base=root/"base",token=root/"token",relation=root/"relation",out=root/"final",
            reference=root,split=root/"SPLIT.json",val=root/"val.json",domain="Synthetic",cache=None)
        args.out.mkdir()
        pseudo=lambda p:dict(sample_id=p+"-synthetic",split=p,retained_original_step_ids=[1,2,4,5,7],
                          step_hallucination=[0,1,0,0,1],prefix_hallucination=[0,1,1,0,1])
        split={"domains":{"Synthetic":{"records":[pseudo("val"),pseudo("test")]}}}
        g.write(args.split,split)
        probs=np.asarray([[.10,.04,.86],[.6,.2,.2],[.5,.4,.1],[.47,.12,.41],[.40,.23,.37]])
        ref=g.rows_and_history(split,"Synthetic","val")
        parent=state_model.StateModel(12).state_dict()
        tags=("base","relation","token")
        metadata={}
        for family in tags:
            leaf=getattr(args,family)/"layer_03"
            leaf.mkdir(parents=True)
            net=parent
            if family=="token":
                m=token_model.StateModel(12)
                m.load_parent(parent)
                net=m.state_dict()
            elif family=="relation":
                m=relation_model.StateModel(12,rank=4)
                m.load_state_dict(parent,strict=False)
                net=m.state_dict()
            torch.save(net,leaf/"best.pt")
            g.save(leaf/"val.npz",position_id=ref[0],y=ref[1],c=ref[2],probability=probs)
            meta=dict(arm=family,layer=3,epoch=1 if family=="base" else 0,checkpoint_sha256=g.digest(leaf/"best.pt"),
                      val_prediction_sha256=g.digest(leaf/"val.npz"))
            extra=({"pins":{"parent":metadata["base/3"]["checkpoint_sha256"]}} if family=="token" else
                   {"warm_start_done_sha256":g.digest(args.base/"layer_03/DONE.json")} if family=="relation" else {})
            g.write(leaf/"DONE.json",dict(meta,domain=args.domain,**extra))
            metadata[family+"/3"]=meta
        recipe=dict(family="token_blend",step_members=["base/3","token/3"],prefix_members=["token/3"],
                    token_blend=dict(member="token/3",pooled_step=["base/3"],pooled_inherited=[],
                                     step_weight=.5,inherited_weight=1.))
        q,p=fused_scores(recipe,{"base/3":probs,"token/3":probs})
        step,prefix=g.rank_auc(ref[1],q),g.rank_auc(ref[2],p)
        recipe.update(step_AUROC=step,prefix_AUROC=prefix,min_gain=0.,mean_gain=0.,unique_members=2)
        val=dict(domain=args.domain,status="VAL_ONLY",reference_layers=64,reference="base/3",selection=recipe,
                 candidates=[recipe],split_manifest_sha256=g.digest(args.split),positions=len(q),
                 selected_members={n:metadata[n] for n in ["base/3","token/3"]})
        g.write(args.val,dict(val,split_manifest_sha256=None))
        rejects(lambda:g.freeze(args))
        bad=dict(recipe,step_AUROC=step-.01)
        g.write(args.val,dict(val,selection=bad,candidates=[bad]))
        rejects(lambda:g.freeze(args))
        g.write(args.val,val)
        g.freeze(args)
        g.freeze(args)
        # Perturbing native VAL order fails even under an updated member hash.
        sp=root/"wrong_split.json"
        altered=json.loads(json.dumps(split))
        altered["domains"][args.domain]["records"][0]["sample_id"]="different"
        g.write(sp,altered)
        args.split=sp
        g.write(args.val,dict(val,split_manifest_sha256=g.digest(sp)))
        rejects(lambda:g.freeze(args))
        args.split=root/"SPLIT.json"
        g.write(args.val,val)
        for family in ("relation","token"):
            leaf=getattr(args,family)/"layer_03"
            assert g.parent_equivalence(family,leaf/"best.pt",metadata[family+"/3"],args.base)["layer"]==3
            w=torch.load(leaf/"best.pt",weights_only=True)
            key="endpoint.weight" if family=="token" else "prefix_relation.readout.weight"
            w[key][0,0]=.1
            torch.save(w,leaf/"modified.pt")
            rejects(lambda:g.parent_equivalence(family,leaf/"modified.pt",metadata[family+"/3"],args.base))
        test=g.rows_and_history(split,args.domain)
        g.save(args.base/"test.npz",position_id=test[0],y=test[1],c=test[2],probability=probs)
        end=dict(selection=metadata["base/3"],prediction_sha256=g.digest(args.base/"test.npz"))
        g.write(args.base/"TEST_COMPLETE.json",end)
        rejects(lambda:g.retrieve_previous(args.base,metadata["base/3"],test,args.domain,g.digest(args.split)))
        g.write(args.base/"INDEPENDENT_ACCEPTANCE.json",dict(end,domain=args.domain,status="INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED",
                 split_sha256=g.digest(args.split),checks={"ids_labels_coverage":True}))
        with patch.dict(sys.modules,worker=SimpleNamespace(HERE=root,m=SimpleNamespace(setup=lambda:None))):
            g.run(args)
            g.audit(args)
        report=g.js(args.out/"INDEPENDENT_ACCEPTANCE.json")
        assert report["positions"]==5 and report["components"]["base/3"]["source"]=="verified_archived_scores"
        assert report["components"]["token/3"]["source"]=="verified_equivalent_component"
        marker=root/"fixture.started"
        g.write(marker,dict(checkpoint="ckpt",frozen_sha256="fr"))
        assert np.array_equal(g.unreceipted(args.base/"test.npz",marker,"ckpt","fr",test),probs)
        rejects(lambda:g.unreceipted(args.base/"test.npz",marker,"ckpt","other",test))
        rejects(lambda:g.unreceipted(root/"missing.npz",marker,"ckpt","fr",test))
    print("PASS synthetic frozen VAL membership/ranks, epoch-zero token and relation identity, "
          "nonzero residual rejection, accepted archive reuse, marker recovery and independent TEST metrics")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference",type=Path,default=Path(__file__).resolve().parents[3]/
                        "workspaces/streaming_hd/ours/error_state_filter_simple_events_seed43_20261208")
    main(parser.parse_args().reference)
