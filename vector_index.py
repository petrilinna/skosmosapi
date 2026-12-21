"""Optional F8 exact cosine retrieval over an explicitly exported vocabulary corpus.

Build offline against a verified frozen export. No database or network download during
index loading; not a claim that the export contains all vocabularies. No pickle.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import tempfile
import numpy as np
from semantic_service import get_encoder, text, iri, cosine, digest, candidate_text, Unavailable

INDEX_VERSION="SADAP-F-vector-index-0.1"
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def rows(p):
    with Path(p).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c=json.loads(line)
                iri(c["uri"]);iri(c["graph"]);text(c["label"],"label")
                if c.get("definition") is not None:text(c["definition"],"definition")
                yield {k:c.get(k) for k in ("uri","graph","label","definition","label_language","definition_language")}
def build(corpus,out,encoder,snapshot,attestation):
    import re
    if not re.fullmatch(r"sha256:[a-f0-9]{64}",snapshot) or not attestation.strip():raise ValueError("Verified frozen export snapshot and operator evidence required")
    corpus,out=Path(corpus),Path(out)
    if out.exists():raise ValueError("Use a new empty/nonexistent directory; never replace the active index in place")
    export_hash=sha(corpus);n=sum(1 for _ in rows(corpus))
    if n<1:raise ValueError("Empty corpus")
    out.mkdir(parents=True)
    dim=encoder.info["vector_dimension"]
    arr=np.lib.format.open_memmap(out/"vectors.npy",mode="w+",dtype="float32",shape=(n,dim))
    metadata=out/"concepts.jsonl";seen=set();batch=[];offset=0
    with metadata.open("w",encoding="utf-8") as f:
        def flush():
            nonlocal offset
            if not batch:return
            vectors,truncated=encoder.encode([candidate_text(c) for c in batch])
            arr[offset:offset+len(batch)]=vectors
            for c,t in zip(batch,truncated):
                f.write(json.dumps({**c,"truncated":bool(t)},ensure_ascii=False,separators=(",",":"))+"\n")
            offset+=len(batch);batch.clear()
        for c in rows(corpus):
            k=(c["uri"],c["graph"],c["label"],c["definition"])
            if k in seen:raise ValueError("Duplicate corpus concept/text; clean input")
            seen.add(k);batch.append(c)
            if len(batch)==64:flush()
        flush()
    arr.flush();del arr
    if offset!=n or sha(corpus)!=export_hash:raise ValueError("Corpus changed during build")
    result={"version":INDEX_VERSION,"rows":n,"model":encoder.info,"corpus_sha256":export_hash,
            "vocabulary_snapshot":snapshot,"operator_attestation":attestation,
            "files":{k:sha(out/k) for k in ("vectors.npy","concepts.jsonl")},
            "scope":"Exact cosine over PROVIDED exported corpus; completeness independently determined"}
    (out/"manifest.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

_verified={}
def open_index(root,encoder):
    p=Path(root);manifest=load(p/"manifest.json");mh=sha(p/"manifest.json")
    if manifest.get("version")!=INDEX_VERSION or manifest.get("model")!=encoder.info:raise Unavailable("Index model/version mismatch; rebuild the index")
    # Require immutable deployment mount; re-check when size or modification time changes.
    key=(str(p.resolve()),mh,tuple((k,(p/k).stat().st_size,(p/k).stat().st_mtime_ns) for k in ("vectors.npy","concepts.jsonl")))
    if key not in _verified:
        if set(manifest.get("files",{}))!={"vectors.npy","concepts.jsonl"} or any(sha(p/k)!=h for k,h in manifest["files"].items()):raise Unavailable("Index file digest mismatch")
        _verified.clear();_verified[key]=True
    a=np.load(p/"vectors.npy",mmap_mode="r",allow_pickle=False)
    if a.shape!=(manifest["rows"],encoder.info["vector_dimension"]) or a.dtype!=np.dtype("float32"):raise Unavailable("Index vector shape/type mismatch")
    return manifest,mh,a
def search(inputs,encoder):
    q=text(inputs.get("query"),"query");k=inputs.get("top_k",10)
    if type(k) is not int or not 1<=k<=25:raise ValueError("top_k must be 1–25")
    root=os.getenv("SEMANTIC_INDEX_DIR")
    if not root:raise Unavailable("Optional offline vector index is not configured")
    try:
        m,mh,a=open_index(root,encoder)
        v,trunc=encoder.encode([q]);v=np.asarray(v[0],dtype=np.float32)
        # Exact search in bounded memory; tie-breaking by original index.
        import heapq
        heap=[]
        for start in range(0,len(a),8192):
            chunk=a[start:start+8192];norm=np.linalg.norm(chunk,axis=1)*np.linalg.norm(v)
            if np.any(norm<=0):raise Unavailable("Zero vector in index")
            score=(chunk@v)/norm
            if not np.all(np.isfinite(score)):raise Unavailable("Nonfinite index score")
            for j,s in enumerate(score):
                item=(float(s),-(start+j))
                if len(heap)<k:heapq.heappush(heap,item)
                elif item>heap[0]:heapq.heapreplace(heap,item)
        ids={-i:s for s,i in heap};results=[]
        with (Path(root)/"concepts.jsonl").open(encoding="utf-8") as f:
            for i,line in enumerate(f):
                if i in ids:
                    c=json.loads(line)
                    results.append({"candidate":c,"score":round(max(-1.,min(1.,ids[i])),8),"index_row":i})
        if len(results)!=len(ids):raise Unavailable("Index metadata rows missing")
        results.sort(key=lambda r:(-r["score"],r["index_row"]))
        return {"status":"MEASURED","algorithm":"exact-index-cosine-v1","model":encoder.info,"query_truncated":bool(trunc[0]),
                "index_manifest_sha256":mh,"index_corpus_sha256":m["corpus_sha256"],"vocabulary_snapshot":m["vocabulary_snapshot"],
                "index_attestation":m["operator_attestation"],"indexed_rows":m["rows"],"ranked":results,
                "scope":m["scope"]}
    except (OSError,ValueError,KeyError) as e:raise Unavailable("Index unavailable or invalid; inspect deployment artifact") from e
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("corpus");p.add_argument("output");p.add_argument("--snapshot",required=True);p.add_argument("--attestation",required=True)
    args=p.parse_args();print(json.dumps(build(args.corpus,args.output,get_encoder(),args.snapshot,args.attestation),indent=2))
