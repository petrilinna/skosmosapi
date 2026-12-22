"""Read-only semantic analysis. No LLM judgements, RDF link assertions or source confirmation."""
from collections import deque
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import math
import os
import re
import threading
import time
import uuid
from urllib.parse import urlsplit

VERSION = "SADAP-F-service-0.1"
MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MODEL_REVISION="e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
SKOS = "http://www.w3.org/2004/02/skos/core#"
PREFIX = "PREFIX skos: <"+SKOS+">\n"
REL = "(skos:broader|^skos:narrower)"
MAX_TEXT = 4000
MAX_CANDIDATES = 25
MAX_DEPTH = 20
MAX_NODES = 2000
MAX_EDGES = 5000
MAX_IC = 30
class Unavailable(Exception): pass

def canonical(x):
    def norm(v):
        if type(v) is float and v.is_integer():return int(v)
        if isinstance(v,dict):return {k:norm(w) for k,w in v.items()}
        if isinstance(v,list):return [norm(w) for w in v]
        return v
    return json.dumps(norm(x),ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
def digest(x): return hashlib.sha256(canonical(x).encode()).hexdigest()
def envelope(operation,inputs,result):
    body={"service_version":VERSION,"operation":operation,"inputs":inputs,"input_sha256":digest(inputs),"result":result}
    return {**body,"response_id":str(uuid.uuid4()),"result_sha256":digest(body)}
def text(value,name="text"):
    if not isinstance(value,str) or not value.strip() or len(value)>MAX_TEXT or any(ord(c)<32 and c not in "\n\r\t" for c in value) or any(0xD800<=ord(c)<=0xDFFF for c in value):
        raise ValueError(f"{name} must be a nonempty string of at most {MAX_TEXT} characters")
    return value
def iri(value):
    if not isinstance(value,str) or len(value)>2048 or any(ord(c)<33 or c in '<>"{}|^\x60\\' or c.isspace() for c in value):
        raise ValueError("Invalid graph/concept IRI")
    parts=urlsplit(value)
    if parts.scheme not in ("http","https") or not parts.netloc: raise ValueError("Use HTTP(S) graph/concept IRIs")
    return "<"+value+">"
def revision():
    rev=os.getenv("SEMANTIC_MODEL_REVISION",DEFAULT_MODEL_REVISION).strip().lower()
    if not re.fullmatch(r"[a-f0-9]{40}",rev):raise Unavailable("Configure SEMANTIC_MODEL_REVISION to the verified 40-character model commit")
    return rev
def packages():
    result={}
    for name in ("sentence-transformers","torch","transformers","numpy","huggingface-hub"):
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result[name]=None
    return result

class Encoder:
    """Fixed multilingual CPU model; load lazily, no mutable 'main' alias or remote code."""
    def __init__(self):
        self.rev=revision()
        try:
            from sentence_transformers import SentenceTransformer
            import torch
            torch.set_num_threads(max(1,min(4,int(os.getenv("SEMANTIC_CPU_THREADS","2")))))
            self.model=SentenceTransformer(MODEL_ID,revision=self.rev,device="cpu",trust_remote_code=False,
                local_files_only=os.getenv("SEMANTIC_LOCAL_ONLY","true").lower()=="true",
                model_kwargs={"use_safetensors":True})
        except Exception as exc:
            raise Unavailable("Pinned embedding model unavailable; check image dependencies/cache/revision") from exc
        self.model.eval()
        self.info={"model_id":MODEL_ID,"model_revision":self.rev,"device":"cpu","packages":packages(),
                   "max_seq_length":int(self.model.max_seq_length),"vector_dimension":int(self.model.get_sentence_embedding_dimension()),
                   "normalization":"L2","execution_kind":"REAL_MODEL"}
    def encode(self,values):
        # Record actual truncation and avoid silent semantic loss.
        tokenizer=self.model.tokenizer
        lengths=[len(tokenizer.encode(v,add_special_tokens=True,truncation=False)) for v in values]
        arr=self.model.encode(values,batch_size=8,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
        return arr,[n>self.info["max_seq_length"] for n in lengths]

_encoder=None
_lock=threading.Lock()
def get_encoder():
    global _encoder
    with _lock:
        if _encoder is None:_encoder=Encoder()
        return _encoder
def model_info():
    try:rev=revision()
    except Unavailable:rev=None
    return {"model_id":MODEL_ID,"model_revision":rev,"status":"LOADED" if _encoder else "CONFIGURED_NOT_LOADED" if rev else "NOT_CONFIGURED",
            "packages":packages(),"algorithms":["cosine","cosine_matrix","ancestor_path","wu_palmer","resnik_intrinsic","lin_intrinsic"],
            "scope":"Configuration is not a successful model execution"}

def cosine(a,b):
    na=math.sqrt(sum(float(x)**2 for x in a)); nb=math.sqrt(sum(float(x)**2 for x in b))
    if not na or not nb or len(a)!=len(b):raise Unavailable("Invalid/zero embedding")
    v=sum(float(x)*float(y) for x,y in zip(a,b))/(na*nb)
    if not math.isfinite(v):raise Unavailable("Nonfinite embedding score")
    return round(max(-1.,min(1.,v)),8)

def similarity(inputs,encoder_factory=get_encoder):
    a=text(inputs.get("text_a"),"text_a");b=text(inputs.get("text_b"),"text_b")
    encoder=encoder_factory();vectors,trunc=encoder.encode([a,b])
    return {"status":"MEASURED","algorithm":"cosine-v1","model":encoder.info,
            "similarity":cosine(vectors[0],vectors[1]),"truncated":trunc,"scope":"Text similarity, not equivalence probability"}

def semantic_matrix(inputs,encoder_factory=get_encoder):
    """Bounded square/rectangular cosine matrix; no scores for truncated texts."""
    def batch(key,values):
        if not isinstance(values,list) or not 1<=len(values)<=20:
            raise ValueError(f"{key} must contain 1–20 texts")
        values=[text(v,key) for v in values]
        if len(set(values))!=len(values):raise ValueError("Duplicate texts in batch")
        return values
    if set(inputs)!={"texts_a","texts_b"}:raise ValueError("Provide texts_a and texts_b (null for square)")
    a=batch("texts_a",inputs["texts_a"]);b=a if inputs["texts_b"] is None else batch("texts_b",inputs["texts_b"])
    union=list(dict.fromkeys(a+b))
    encoder=encoder_factory();vectors,trunc=encoder.encode(union)
    idx={v:i for i,v in enumerate(union)}
    ta=[bool(trunc[idx[v]]) for v in a];tb=[bool(trunc[idx[v]]) for v in b]
    matrix=[[None if ta[i] or tb[j] else cosine(vectors[idx[x]],vectors[idx[y]]) for j,y in enumerate(b)] for i,x in enumerate(a)]
    return {"status":"MEASURED","algorithm":"cosine-matrix-v1","model":encoder.info,
            "matrix":matrix,"truncated_a":ta,"truncated_b":tb,
            "scope":"Text similarity, not equivalence probability"}

def candidate(c):
    if not isinstance(c,dict):raise ValueError("Candidate must be an object")
    uri=c.get("uri");graph=c.get("graph");iri(uri);iri(graph)
    rid=c.get("response_id")
    if not isinstance(rid,str) or not rid.strip() or len(rid)>200:raise ValueError("Candidate requires original search response_id")
    label=text(c.get("label"),"label")
    d=c.get("definition")
    if d is not None: text(d,"definition")
    for k in ("label_language","definition_language"):
        if c.get(k) is not None and (not isinstance(c[k],str) or len(c[k])>40):raise ValueError("Invalid candidate language")
    # Explicit, order-stable formatting with no invented definition.
    return {"uri":uri,"graph":graph,"response_id":rid,"label":label,"definition":d,
            "label_language":c.get("label_language"),"definition_language":c.get("definition_language")}
def candidate_text(c):
    return c["label"] + ("\n"+c["definition"] if c.get("definition") else "")
def rank(inputs,encoder_factory=get_encoder):
    query=text(inputs.get("query"),"query"); cs=inputs.get("candidates")
    if not isinstance(cs,list) or not 1<=len(cs)<=MAX_CANDIDATES:raise ValueError("Provide 1–25 candidates")
    cs=[candidate(c) for c in cs]
    keys=[canonical(c) for c in cs]
    if len(set(keys))!=len(keys):raise ValueError("Duplicate candidate evidence")
    encoder=encoder_factory();vectors,trunc=encoder.encode([query]+[candidate_text(c) for c in cs])
    result=[{"candidate_index":i,"candidate":c,"score":cosine(vectors[0],vectors[i+1]),
             "text_basis":"LABEL_AND_DEFINITION" if c["definition"] else "LABEL_ONLY","truncated":bool(trunc[0] or trunc[i+1])} for i,c in enumerate(cs)]
    result.sort(key=lambda r:(-r["score"],r["candidate"]["uri"],r["candidate"]["graph"],r["candidate_index"]))
    return {"status":"MEASURED","algorithm":"cosine-candidate-rank-v1","model":encoder.info,"ranked":result,
            "scope":"Scores caller-supplied search evidence, not independent RDF verification or equivalence"}

class FusekiGraph:
    def __init__(self,endpoint):self.endpoint=endpoint;self.deadline=time.monotonic()+80
    def select(self,query):
        import requests
        try:
            remaining=self.deadline-time.monotonic()
            if remaining<=0:raise Unavailable("Hierarchy query time budget reached")
            r=requests.post(self.endpoint,data={"query":PREFIX+query},headers={"Accept":"application/sparql-results+json"},timeout=(min(5,remaining),min(25,remaining)))
            r.raise_for_status()
            return r.json()["results"]["bindings"]
        except Exception as exc:raise Unavailable("Fuseki read failed or timed out") from exc
    def exists(self,graph,uris):
        g=iri(graph);vals=" ".join(iri(u) for u in uris)
        q="SELECT DISTINCT ?u WHERE { VALUES ?u { "+vals+" } GRAPH "+g+" { { ?u a skos:Concept } UNION { ?u skos:prefLabel ?label } } }"
        return {r["u"]["value"] for r in self.select(q)}
    def direct(self,graph,uris,direction="parents"):
        g=iri(graph);vals=" ".join(iri(u) for u in uris)
        edge="?u "+REL+" ?v" if direction=="parents" else "?v "+REL+" ?u"
        q="SELECT DISTINCT ?u ?v WHERE { VALUES ?u { "+vals+" } GRAPH "+g+" { "+edge+" . FILTER(isIRI(?v)) } } ORDER BY ?u ?v LIMIT "+str(MAX_EDGES+1)
        rows=self.select(q)
        if len(rows)>MAX_EDGES:raise Unavailable("Direct-edge response exceeded safety bound")
        return [(r["u"]["value"],r["v"]["value"]) for r in rows]
    def counts(self,graph,uris):
        """Intrinsic IC over explicitly typed SKOS concepts, named graph only, not term frequency."""
        if len(uris)>MAX_IC:raise Unavailable("Too many ancestors for on-demand IC")
        g=iri(graph);vals=" ".join(iri(u) for u in uris)
        total=self.select("SELECT (COUNT(DISTINCT ?c) AS ?n) WHERE { GRAPH "+g+" { ?c a skos:Concept . FILTER(isIRI(?c)) } }")
        n=int(total[0]["n"]["value"])
        # A typed ancestor counts itself via zero-length path. Unclassified concepts are NOT_CHECKED.
        rows=self.select("SELECT ?u (COUNT(DISTINCT ?d) AS ?n) WHERE { VALUES ?u { "+vals+" } GRAPH "+g+
            " { ?u a skos:Concept . ?d a skos:Concept ; "+REL+"* ?u . FILTER(isIRI(?d)) } } GROUP BY ?u")
        counts={r["u"]["value"]:int(r["n"]["value"]) for r in rows}
        if n<1 or set(counts)!=set(uris) or any(not 1<=c<=n for c in counts.values()):raise Unavailable("Incomplete typed-concept IC counts")
        return n,counts

def depth_arg(x):
    if type(x) is not int or not 1<=x<=MAX_DEPTH:raise ValueError("max_depth must be 1–20")
    return x
def collect(backend,graph,starts,max_depth):
    """Bounded upward closure. Check boundary parent edges; never report absent path from truncation."""
    starts=list(dict.fromkeys(starts))
    if backend.exists(graph,starts)!=set(starts):raise Unavailable("One or more IRIs not found in the named graph")
    adj={};front=set(starts);seen=set(starts);edges=set()
    for depth in range(max_depth+1):
        next_nodes=set()
        ordered=sorted(front)
        for i in range(0,len(ordered),100):
            batch=ordered[i:i+100]
            for u in batch:adj[u]=set()
            for u,v in backend.direct(graph,batch):
                if u not in adj:raise Unavailable("Unexpected hierarchy response")
                if v not in seen and depth==max_depth:return adj,False,"depth limit reached"
                adj[u].add(v);edges.add((u,v))
                if len(edges)>MAX_EDGES:return adj,False,"edge limit reached"
                if v not in seen: next_nodes.add(v)
            if len(seen|next_nodes)>MAX_NODES:return adj,False,"node limit reached"
        if not next_nodes:return adj,True,None
        seen|=next_nodes;front=next_nodes
    return adj,False,"depth limit reached"
def distances(adj,start):
    d={start:0};q=deque([start])
    while q:
        u=q.popleft()
        for v in sorted(adj.get(u,())):
            if v not in d:d[v]=d[u]+1;q.append(v)
    return d
def root_depths(adj):
    # Longest root depth, root=1; reject cycles rather than treating graph as a tree.
    children={u:set() for u in adj}; pending={u:len(p) for u,p in adj.items()}
    for u,parents in adj.items():
        for p in parents:
            if p not in children:raise Unavailable("Incomplete parent closure")
            children[p].add(u)
    q=deque(sorted(u for u,n in pending.items() if not n));done={u:1 for u in q}
    while q:
        u=q.popleft()
        for c in sorted(children[u]):
            done[c]=max(done.get(c,1),done[u]+1);pending[c]-=1
            if pending[c]==0:q.append(c)
    if any(pending.values()):raise Unavailable("Hierarchy contains a cycle")
    return done

def hierarchy(inputs,backend):
    g=inputs.get("graph");u=inputs.get("uri");iri(g);iri(u)
    depth=depth_arg(inputs.get("max_depth",12))
    adj,complete,reason=collect(backend,g,[u],depth)
    children=backend.direct(g,[u],"children")
    return {"status":"MEASURED" if complete else "NOT_CHECKED","reason":reason,"complete_ancestor_closure":complete,
            "parents":sorted(adj.get(u,[])),"children":sorted({v for _,v in children}),
            "ancestor_edges":[[c,p] for c in sorted(adj) for p in sorted(adj[c])],
            "scope":"Direct SKOS broader/narrower edges; children are immediate, not full descendant closure"}
def concept_distance(inputs,backend):
    ga,gb=inputs.get("graph_a"),inputs.get("graph_b");a,b=inputs.get("uri_a"),inputs.get("uri_b")
    for v in (ga,gb,a,b):iri(v)
    md=depth_arg(inputs.get("max_depth",12));inc=inputs.get("include_ic",False)
    if type(inc) is not bool:raise ValueError("include_ic must be boolean")
    blank={"status":"NOT_CHECKED","ancestor_path_distance":None,"path_similarity":None,"wu_palmer":None,"resnik":None,"lin":None,"ic_status":"NOT_CHECKED"}
    if ga!=gb:return {**blank,"reason":"Different named graphs; no assumed cross-scheme hierarchy"}
    adj,complete,reason=collect(backend,ga,[a,b],md)
    edges=[[c,p] for c in sorted(adj) for p in sorted(adj[c])]
    base={**blank,"complete_ancestor_closure":complete,"ancestor_edges":edges,"edge_sha256":digest(edges)}
    if not complete:return {**base,"reason":reason}
    da,db=distances(adj,a),distances(adj,b); common=set(da)&set(db)
    try:depth=root_depths(adj)
    except Unavailable as e:return {**base,"reason":str(e)}
    if not common:return {**base,"status":"NO_PATH","reason":"No common ancestor in complete named-graph closure"}
    lcs=min(common,key=lambda u:(da[u]+db[u],u)); dist=da[lcs]+db[lcs]
    # Choose the maximum WUP over common ancestors in a polyhierarchy.
    wu=lambda u:2*depth[u]/(2*depth[u]+da[u]+db[u])
    wnode=min(common,key=lambda u:(-wu(u),u))
    result={**base,"status":"MEASURED","ancestor_path_distance":dist,"path_similarity":round(1/(1+dist),8),
        "path_common_ancestor":lcs,"wu_palmer":round(wu(wnode),8),"wu_palmer_ancestor":wnode,
        "wu_palmer_root_depth":depth[wnode],"ancestor_distances":[da[wnode],db[wnode]],
        "scope":"Shortest path via a common ancestor, not arbitrary undirected links; direct SKOS hierarchy only; longest-root-depth WUP variant"}
    if inc:
        try:
            n,counts=backend.counts(ga,sorted(common|{a,b}))
            ic=lambda u:-math.log(counts[u]/n)
            mica=min(common,key=lambda u:(-ic(u),u));val=ic(mica);den=ic(a)+ic(b)
            if val>min(ic(a),ic(b))+1e-10:raise Unavailable("Nonmonotonic intrinsic IC counts")
            result.update(ic_status="MEASURED",resnik=round(val,8),lin=round(2*val/den,8) if den>0 else None,
                          ic_method="intrinsic-descendant-count-v1",ic_total_typed_concepts=n,ic_counts=counts,ic_common_ancestor=mica,
                          ic_scope="Natural logarithm of typed descendant fraction (including self); not corpus frequencies")
        except Unavailable as e:result.update(ic_reason=str(e))
    else:result["ic_reason"]="Not requested"
    return result

def run(operation,inputs,endpoint):
    if not isinstance(inputs,dict):raise ValueError("JSON object required")
    handlers={"matrix":lambda:semantic_matrix(inputs),"text-similarity":lambda:similarity(inputs),"rank":lambda:rank(inputs),
              "hierarchy":lambda:hierarchy(inputs,FusekiGraph(endpoint)),
              "distance":lambda:concept_distance(inputs,FusekiGraph(endpoint)),
              "model-info":model_info}
    if operation=="search":
        from vector_index import search
        handlers["search"]=lambda:search(inputs,get_encoder())
    if operation not in handlers:raise ValueError("Unknown semantic operation")
    try:result=handlers[operation]()
    except Unavailable as e:result={"status":"NOT_CHECKED","reason":str(e)}
    if operation in {"distance","hierarchy"}:result["backend_endpoint_sha256"]=hashlib.sha256(endpoint.encode()).hexdigest()
    return envelope(operation,inputs,result)
