"""Sample eight native tokens per retained step and preserve the complete endpoint.

Data layout per packed step: fixed exponential e, native endpoint, 8 x 19 token
channels (parent Step/correction/reentry logits, 16 seeded directions), 8 masks.
All masks flag real sampled tokens. Selecting retained steps precedes this module.
"""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


SAMPLES = 8
DIRECTIONS = 16
CHANNELS = 3 + DIRECTIONS


def make_projection(checkpoint, layer):
    """Produce fixed FP32 CPU token projection (weight, bias) from a single layer."""
    if not 1 <= layer <= 64:
        raise ValueError("Expected a Qwen layer in 1..64")
    state = (torch.load(checkpoint, map_location="cpu", weights_only=True)
             if isinstance(checkpoint,(str,Path)) else checkpoint)
    heads = ("step", "recovery", "reentry")
    rows = torch.cat([state[h+".weight"].detach().cpu().float() for h in heads])
    offsets = torch.cat([state[h+".bias"].detach().cpu().float() for h in heads])
    if rows.ndim != 2 or len(rows) != 3 or offsets.shape != (3,):
        raise ValueError("Expected three scalar parent linear heads")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([43,layer,rows.shape[1]])))
    axes = rng.standard_normal((DIRECTIONS, rows.shape[1]), dtype=np.float32)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    return torch.cat((rows,torch.from_numpy(axes))),torch.cat((offsets,torch.zeros(DIRECTIONS)))


def quantile_offsets(length):
    """Unique rounded equal quantiles including first and last native token."""
    if length < 1:
        raise ValueError("Empty retained step")
    n = min(SAMPLES,length)
    if n == 1:
        return np.zeros(1,np.int64)
    return (2*np.arange(n)*(length-1)+(n-1))//(2*(n-1))


def as_float(raw):
    if raw.dtype == np.dtype("<u2"):
        return (raw.astype(np.uint32) << 16).view(np.float32)
    if raw.dtype != np.float32:
        raise TypeError("Provide native BF16 uint16 bits or decoded FP32 features")
    return raw


def transform_trajectory(visible, spans, origin, projection, pooler, pooled=None):
    """Fused native-span readout. A cached pooled array enables sparse token reads.

    visible indexes the native token corresponding to origin at row zero.
    spans are the ordered, retained absolute [start,end) token ranges only.
    A BF16 memory map may be supplied; temporary dense work is bounded by a
    single retained step for pooling and by eight tokens per step for scoring.
    """
    if isinstance(visible,torch.Tensor):
        visible = visible.detach().cpu()
        if visible.dtype == torch.bfloat16:
            visible = visible.view(torch.uint16)
        visible = visible.numpy()
    width = projection[0].shape[1]
    if visible.ndim != 2 or visible.shape[1] != width:
        raise ValueError("Native and learned projection widths differ")
    spans = np.asarray(spans)
    if spans.ndim != 2 or not len(spans) or spans.shape[1] != 2 or spans.dtype.kind not in "iu":
        raise ValueError("Invalid retained spans")
    offsets = spans.astype(np.int64)-int(origin)
    if (offsets[0,0] < 0 or offsets[-1,1] > len(visible)
            or np.any(offsets[:,1] <= offsets[:,0]) or np.any(offsets[1:,0] < offsets[:-1,1])):
        raise ValueError("Retained spans must be increasing, nonempty and within visible rows")
    count = len(spans)
    provided_pool = pooled is not None
    if provided_pool:
        if pooled.shape != (count,width) or pooled.dtype != np.float32:
            raise ValueError("Wrong cached pool for retained positions")
        pooled = pooled.copy()
    else:
        pooled = np.empty((count,width),np.float32)
    endpoint = np.empty((count,width), dtype="<u2")
    sampled = np.zeros((count,SAMPLES,CHANNELS),np.float32)
    valid = np.zeros((count,SAMPLES),bool)
    # Use a single matrix product per small group of steps. Keep the temporaries
    # bounded on long trajectories, without decoding payloads of omitted steps.
    for start in range(0,count,32):
        stop = min(start+32,count)
        tokens = []
        for i in range(start,stop):
            a,b = offsets[i]
            indices = quantile_offsets(b-a)
            if provided_pool:
                chosen = visible[a+indices]
            else:
                native_step = as_float(visible[a:b])
                pooled[i] = pooler(native_step,[(0,b-a)],0,("step_exp",))["step_exp"][0]
                chosen = native_step[indices]
            chosen = as_float(chosen)
            tokens.append(chosen)
            if visible.dtype == np.dtype("<u2"):
                endpoint[i] = chosen[-1].view(np.uint32) >> 16
            else:
                endpoint[i] = torch.from_numpy(chosen[-1].copy()).to(torch.bfloat16).view(torch.uint16).numpy()
            valid[i,:len(indices)] = True
        flat = torch.from_numpy(np.concatenate(tokens))
        encoded = torch.nn.functional.linear(flat, *projection).numpy()
        sampled[start:stop][valid[start:stop]] = encoded
    if not np.isfinite(pooled).all() or not np.isfinite(sampled).all():
        raise ValueError("Nonfinite pooled/token rows")
    return dict(pooled=pooled,endpoint_bits=endpoint,sampled=sampled,valid=valid)


def pack_rows(block,device="cuda"):
    base,end,tokens,valid = (block[k] for k in ("pooled","endpoint_bits","sampled","valid"))
    t,width = base.shape
    if (end.shape != base.shape or end.dtype != np.dtype("<u2") or base.dtype != np.float32
            or tokens.shape != (t,SAMPLES,CHANNELS) or tokens.dtype != np.float32
            or valid.shape != (t,SAMPLES) or valid.dtype != bool
            or not valid[:,0].all() or np.any(valid[:,1:] & ~valid[:,:-1])):
        raise ValueError("Malformed cached token block")
    return torch.from_numpy(np.concatenate((base,as_float(end),tokens.reshape(t,-1),valid),axis=1)).to(device)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def physical_layout(ref, domain, physical, plan, volume=Path("/workspace/qwen_relation")):
    """Reconstruct the frozen legacy layout using only IDs, spans and receipts.

    The authoritative split remaps trajectories across three old storage shards.
    The cache identifies original row order, so the ID list covers a whole shard.
    No Step/Prefix target, score or model is consulted for these offsets.
    """
    root = volume/domain/physical
    receipt = root/"TOKEN_WRITE_RECEIPT.json"
    if not receipt.exists():
        receipt = root/"TOKEN_FEATURE_MANIFEST.json"
    offsets_path = root/"TOKEN_OFFSETS.json"
    index_path = volume/"indexes/qwen_c18_frozen_history_20261114"/f"{domain}.{physical}.json"
    meta,index,entries = (ref.m.rd(p) for p in (receipt,index_path,offsets_path))
    if (meta["full_native_SHA256"] != index["full_sha"] or meta["domain"] != domain
            or meta["split"] != physical or meta["width"] != 5120 or meta["dtype"] != "bfloat16_bits"
            or meta["model_revision"] != meta["tokenizer_revision"]
            or meta["model_revision"] != "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"):
        raise ValueError("Native receipt identity does not match the frozen Qwen source")
    offsets_sha = file_sha(offsets_path)
    if meta.get("offsets_SHA256",offsets_sha) != offsets_sha:
        raise ValueError("Native offsets lack their expected integrity")
    offsets = {r["sample_id"]:r for r in entries}
    retained = {r["sample_id"]:r["retained_original_step_ids"] for r in plan if r["old_split"] == physical}
    ids_order = [r["sample_id"] for r in index["rows"]]
    if (len(ids_order) != len(set(ids_order)) or len(entries) != len(offsets) or len(entries) != meta["rows"]
            or set(ids_order) != set(offsets) or set(ids_order) != set(retained)):
        raise ValueError("Physical layout and logical row IDs disagree")
    keys = []
    history = []
    for native in index["rows"]:
        sid = native["sample_id"]
        ids = retained[sid]
        if not ids:
            continue
        entry = offsets[sid]
        origin,stop = entry["spans"][0]
        spans = native["step_token_spans"][:ids[-1]+1]
        if (ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= len(spans)
                or native["origin"] != origin or entry["token_SHA256"] != native["token_sha"]
                or not all(origin <= a < b <= stop for a,b in spans)
                or not all(x[1] <= y[0] for x,y in zip(spans,spans[1:]))):
            raise ValueError("Unverified native token span")
        keys.extend(f"{sid}:{i}" for i in ids)
        history.append((entry["offset"],sid,origin,spans,ids))
    cursor = 0
    layout = []
    for offset,sid,origin,spans,ids in sorted(history, key=lambda row:row[0]):
        layout.append((offset,sid,origin,spans,slice(cursor,cursor+len(spans)),ids))
        cursor += len(spans)
    pins = dict(receipt=file_sha(receipt),offsets=offsets_sha,history_index=file_sha(index_path),
                positions=hashlib.sha256(json.dumps(keys).encode()).hexdigest())
    return SimpleNamespace(root=root,receipt=meta,pins=pins,history=layout,starts=range(cursor))


class TokenInputs:
    def __init__(self,domain,layer,parts,checkpoint,device="cuda",cache_dir=None,*,allow_frozen_test=False):
        import feature_inputs as ref
        from retained_history import select_retained
        if not (parts and set(parts) <= {"train","val"}) and not (allow_frozen_test and list(parts)==["test"]):
            raise ValueError("Request TRAIN/VAL or explicitly enable the separately frozen final TEST")
        split_sha = ref.m.sha(ref.HERE/"SPLIT.json")
        if split_sha != ref.m.rd(ref.HERE/"config.json")["split_sha256"]:
            raise ValueError("Split manifest does not match the retained-step parent")
        self.data = {part:ref.m.Dataset(domain,part) for part in parts}
        records = [r for data in self.data.values() for r in data.records]
        wanted = {r["sample_id"]:r for r in records}
        if len(wanted) != len(records):
            raise ValueError("Duplicate trajectory identity in requested splits")
        projection = make_projection(checkpoint,layer)
        self.proof = dict(domain=domain,layer=layer,split_sha256=split_sha,checkpoint_sha256=file_sha(checkpoint),
                          code_sha256=file_sha(__file__),pooling_sha256=file_sha(ref.BASE/"a2_original/pooling.py"),
                          samples=SAMPLES,channels=CHANNELS,history="retained_original_step_ids_only",sources=[])
        cache = None
        if cache_dir is not None:
            namespace = hashlib.sha256(json.dumps(self.proof,sort_keys=True).encode()).hexdigest()
            cache = Path(cache_dir)/domain/f"layer_{layer:02d}"/namespace
            cache.mkdir(parents=True,exist_ok=True)
        blocks = {}
        def consume(sid,ids,source_id,build):
            if sid in blocks or list(ids) != wanted[sid]["retained_original_step_ids"]:
                raise ValueError("Duplicate or mismatched original step IDs")
            if cache is None:
                block = build()
            else:
                key = hashlib.sha256(json.dumps([sid,ids,source_id],sort_keys=True).encode()).hexdigest()
                path = cache/(key+".npz")
                receipt = cache/(key+".sha256")
                if path.exists() and receipt.exists():
                    if file_sha(path) != receipt.read_text().strip():
                        raise ValueError("Sampled token cache hash mismatch")
                    with np.load(path,allow_pickle=False) as z:
                        block = {k:z[k] for k in z.files}
                else:
                    block = build()
                    tmp = path.with_suffix(f".{os.getpid()}.pending")
                    with tmp.open("wb") as f:
                        np.savez(f,**block)
                    sha = file_sha(tmp)
                    tmp.replace(path)
                    tmp = receipt.with_suffix(f".{os.getpid()}.sha.pending")
                    tmp.write_text(sha+"\n")
                    tmp.replace(receipt)
            if len(block["valid"]) != len(ids):
                raise ValueError("Token count differs from retained positions")
            blocks[sid] = pack_rows(block,device)

        if domain == "Science":
            from source_cache import get_cache, BASE as science_root
            manifest = science_root/"SCIENCE_MANIFEST.json"
            manifest_sha = ref.m.sha(manifest)
            verified = get_cache(manifest_sha)
            close = ref.m.rd(science_root/"COPY_CLOSEOUT.json")
            if close["status"] != "COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED":
                raise ValueError("Science source unpublished")
            pins = {r["sample_id"]:r for r in ref.m.rd(manifest)["files"]}
            self.proof["sources"].append(dict(manifest_sha256=manifest_sha,
                                              copy_sha256=ref.m.sha(science_root/"COPY_ACCEPTANCE.json")))
            for row in records:
                sid = row["sample_id"]
                ids = row["retained_original_step_ids"]
                pin = pins[sid]
                file = Path(close["destination"])/pin["relative_path"]
                stat = file.stat()
                attestation = verified[sid]["verified"]
                if (attestation["status"] != "verified" or attestation["SHA256"] != pin["SHA256"]
                        or attestation["signature"][:3] != [stat.st_size,stat.st_mtime_ns,stat.st_ino]
                        or row["native_input_SHA256"] != pin["native_input_SHA256"]):
                    raise ValueError("Science native-input or storage identity differs from acceptance")
                spans = select_retained(row["all_spans"],ids)
                layers,n,width = pin["shape"]
                if not 1 <= layer <= layers or width != projection[0].shape[1]:
                    raise ValueError("Science layer or width mismatch")
                def build():
                    offset = verified[sid]["data_offset"]+(layer-1)*n*width*2
                    mem = np.memmap(file,dtype="<u2",mode="r",shape=(n,width),offset=offset)
                    try:
                        return transform_trajectory(mem,spans,row["origin"],projection,ref.pools)
                    finally:
                        mem._mmap.close()
                consume(sid,ids,[pin["SHA256"],attestation["signature"][:3]],build)
        else:
            # Native files use the earlier physical split. Intersect with the
            # current requested sample IDs before indexing any native payload.
            physical_plan = ref.m.rd(ref.HERE/"SPLIT.json")["domains"][domain]["records"]
            for physical in sorted({r["old_split"] for r in records}):
                old = physical_layout(ref,domain,physical,physical_plan)
                name = f"layer_{layer:02d}/reasoning_answer.bf16.npy"
                source = old.root/name
                pin = old.receipt["files"][name]
                stat = source.stat()
                if pin["layer"] != layer or stat.st_size != pin["bytes"]:
                    raise ValueError("Native feature receipt mismatch")
                source_id = dict(old_pins=old.pins,layer_pin=pin,signature=[stat.st_size,stat.st_mtime_ns,stat.st_ino])
                self.proof["sources"].append(dict(physical=physical,**source_id))
                raw = np.load(source,mmap_mode="r",allow_pickle=False)
                cached = None
                try:
                    if raw.dtype != np.dtype("<u2") or raw.shape != (old.receipt["tokens"],projection[0].shape[1]):
                        raise ValueError("Wrong shape or dtype for frozen BF16 source")
                    cached = ref.cached_history(old,domain,physical,layer)
                    for offset,sid,origin,spans,hist,ids in old.history:
                        if sid not in wanted:
                            continue
                        def build():
                            chosen = select_retained(spans,ids)
                            pooled = None if cached is None else select_retained(cached[hist],ids)
                            return transform_trajectory(raw[offset:offset+chosen[-1][1]-origin],chosen,origin,
                                                        projection,ref.pools,pooled)
                        consume(sid,ids,source_id,build)
                finally:
                    raw._mmap.close()
                    if cached is not None:
                        cached._mmap.close()
        if set(blocks) != set(wanted):
            raise ValueError("Native sources fail requested trajectory coverage")
        self.rows = {part:[blocks[r["sample_id"]] for r in data.records] for part,data in self.data.items()}
        for part, rows in self.rows.items():
            if sum(map(len,rows)) != len(self.data[part].keys):
                raise ValueError("Sampled-token row count does not match retained position IDs")
