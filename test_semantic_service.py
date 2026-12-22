"""Offline algorithm and contract tests. Mock vectors/graph are explicitly synthetic."""
import copy
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import semantic_service as s

G="https://test.example/graph"
U=lambda n:"https://test.example/"+n
class Graph:
    def __init__(self,cycle=False):
        self.adj={U("root"):set(),U("animal"):{U("root")},U("fish"):{U("animal")},U("perch"):{U("fish")},U("pike"):{U("fish")},
                  U("geology"):{U("root")},U("volcano"):{U("geology")},U("unrelated"):set()}
        if cycle:self.adj[U("root")].add(U("fish"))
    def exists(self,g,uris):return set(uris)&set(self.adj)
    def direct(self,g,uris,direction="parents"):
        return [(u,p) for u in uris for p in self.adj[u]] if direction=="parents" else [(u,c) for u in uris for c,p in self.adj.items() if u in p]
    def counts(self,g,uris):
        def descend(u):return {u}|{x for c,ps in self.adj.items() if u in ps for x in descend(c)}
        return len(self.adj),{u:len(descend(u)) for u in uris}
class FakeEncoder:
    info={"model_id":"synthetic-fixture","model_revision":"not real","vector_dimension":2,"execution_kind":"MOCK"}
    def encode(self,values):
        return [[1.,0.] if "fish" in v or "perch" in v else [0.,1.] for v in values],[False]*len(values)
def pair(a,b,**kw):return {"uri_a":U(a),"graph_a":G,"uri_b":U(b),"graph_b":G,"max_depth":12,"include_ic":True,**kw}
def c(n):return {"uri":U(n),"graph":G,"response_id":"synthetic","label":n,"definition":None,"label_language":"en","definition_language":None}
class Tests(unittest.TestCase):
    def test_matrix_square_rectangular(self):
        r=s.semantic_matrix({"texts_a":["fish","perch","volcano"],"texts_b":None},FakeEncoder)
        self.assertEqual(r["matrix"],[[1,1,0],[1,1,0],[0,0,1]])
        r=s.semantic_matrix({"texts_a":["fish","volcano"],"texts_b":["perch","fish"]},FakeEncoder)
        self.assertEqual(r["matrix"],[[1,1],[0,0]])
    def test_matrix_truncated_and_limits(self):
        class Trunc(FakeEncoder):
            def encode(self,values):
                vec,_=super().encode(values);return vec,[v=="volcano" for v in values]
        r=s.semantic_matrix({"texts_a":["fish","volcano"],"texts_b":None},Trunc)
        self.assertEqual(r["matrix"],[[1,None],[None,None]])
        for vals in ([],["fish","fish"],[str(i) for i in range(21)]):
            with self.assertRaises(ValueError):s.semantic_matrix({"texts_a":vals,"texts_b":None},FakeEncoder)
    def test_graph_close_far(self):
        near=s.concept_distance(pair("fish","perch"),Graph());far=s.concept_distance(pair("fish","volcano"),Graph())
        self.assertEqual(near["ancestor_path_distance"],1);self.assertEqual(far["ancestor_path_distance"],4)
        for k in ("path_similarity","wu_palmer","resnik","lin"):self.assertGreater(near[k],far[k])
        self.assertEqual(near["ic_status"],"MEASURED")
        self.assertEqual(s.concept_distance(pair("fish","fish"),Graph())["wu_palmer"],1)
    def test_cycle_truncation_no_path(self):
        for g,inp in ((Graph(True),pair("fish","perch")),(Graph(),pair("fish","perch",max_depth=1)),(Graph(),pair("fish","perch",graph_b="https://other.example/graph"))):
            r=s.concept_distance(inp,g);self.assertEqual(r["status"],"NOT_CHECKED");self.assertIsNone(r["wu_palmer"])
        r=s.concept_distance(pair("fish","unrelated"),Graph());self.assertEqual(r["status"],"NO_PATH");self.assertIsNone(r["path_similarity"])
    def test_missing_iri(self):
        with self.assertRaises(s.Unavailable):s.concept_distance(pair("missing","fish"),Graph())
        for bad in ['https://x/> } INSERT DATA {','hey','https://x/\x00','https://x/\\u003e']:
            with self.assertRaises(ValueError):s.iri(bad)
    def test_label_only_and_text_cosine(self):
        r=s.rank({"query":"fish","candidates":[c("volcano"),c("perch")]},FakeEncoder)
        self.assertEqual([x["candidate"]["label"] for x in r["ranked"]],["perch","volcano"])
        self.assertEqual(r["ranked"][0]["text_basis"],"LABEL_ONLY")
        self.assertEqual(s.similarity({"text_a":"fish","text_b":"volcano"},FakeEncoder)["similarity"],0)
        self.assertEqual(s.cosine([1,1],[-1,-1]),-1)
        with self.assertRaises(s.Unavailable):s.cosine([0,0],[1,1])
    def test_envelope_digest_and_no_fake(self):
        a=s.envelope("test",{"x":1.0},{"score":1.0})
        self.assertEqual(a["input_sha256"],s.digest({"x":1}))
        self.assertTrue(a["response_id"])
        with patch.object(s,"get_encoder",side_effect=s.Unavailable("missing model")):
            # default function args intentionally reference actual lazy getter; use missing model revision.
            with patch.dict(os.environ,{"SEMANTIC_MODEL_REVISION":"main"}):
                result=s.run("rank",{"query":"fish","candidates":[c("fish")]},"https://test.example")
        self.assertEqual(result["result"]["status"],"NOT_CHECKED")
        self.assertNotIn("ranked",result["result"])
    def test_index_build_search_tamper(self):
        try:import numpy;from vector_index import build,search
        except ImportError:self.skipTest("numpy optional")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"corpus.jsonl";p.write_text("\n".join(json.dumps(c(n)) for n in ("fish","volcano","perch")))
            root=Path(d)/"index";build(p,root,FakeEncoder(),"sha256:"+"a"*64,"SYNTHETIC TEST ONLY")
            with patch.dict(os.environ,{"SEMANTIC_INDEX_DIR":str(root)}):
                r=search({"query":"fish","top_k":2},FakeEncoder())
                self.assertEqual({x["candidate"]["label"] for x in r["ranked"]},{"fish","perch"})
                with (root/"concepts.jsonl").open("a") as f:f.write("tamper")
                with self.assertRaises(s.Unavailable):search({"query":"fish","top_k":2},FakeEncoder())
if __name__=="__main__":unittest.main()
