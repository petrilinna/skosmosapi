"""Offline regression using stubs for Flask and upstream requests."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
class Response:
    def __init__(self,payload):self.payload=payload;self.headers={}
class Flask:
    def __init__(self,n):pass
    def get(self,p):return lambda f:f
    def post(self,p):return lambda f:f
def load_app():
    flask=types.ModuleType("flask");flask.Flask=Flask;flask.request=types.SimpleNamespace(args={});flask.jsonify=Response
    requests=types.ModuleType("requests");requests.get=lambda *a,**k:None
    with patch.dict(sys.modules,{"flask":flask,"requests":requests}):
        spec=importlib.util.spec_from_file_location("app",Path(__file__).with_name("app.py"));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
def binding(v):return {"value":v}
class Tests(unittest.TestCase):
    def test_deterministic_definition_and_literal(self):
        m=load_app();m.request.args={"term":'x"y'}
        row={"uri":binding("u"),"graph":binding("g"),"label":binding('x"y'),"label_language":binding("en"),"definition_language":binding("en")}
        def request(*args,**kwargs):
            self.assertIn('LCASE("x\\"y")',kwargs["params"]["query"])
            return types.SimpleNamespace(raise_for_status=lambda:None,json=lambda:{"results":{"bindings":[{**row,"definition":binding("Z")},{**row,"definition":binding("A")}]}})
        m.requests.get=request
        res=m.search()
        self.assertEqual(res.payload[0]["definition"],"A")
        self.assertEqual(len(res.payload),1)
        self.assertTrue(res.headers["X-Vocabulary-Response-Id"])
if __name__=="__main__":unittest.main()
