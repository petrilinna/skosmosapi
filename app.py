import os
import json
import uuid
from flask import Flask, request, jsonify
import requests

app = Flask(__name__)

FUSEKI_ENDPOINT = os.environ.get(
    "FUSEKI_ENDPOINT",
    "https://fuseki-skosmos.2.rahtiapp.fi/ds/sparql"
)

@app.get("/")
def root():
    return {
        "service": "Skosmos API",
        "version": "1.1",
        "endpoints": [
            "/health",
            "/search?term=wheat"
        ]
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/search")
def search():
    term = request.args.get("term", "").strip()

    if not term:
        return jsonify({"error": "Missing required query parameter: term"}), 400
    if len(term)>200 or any(ord(c)<32 or ord(c)==127 for c in term):
        return jsonify({"error":"Search term must contain 1-200 characters without control characters"}),400
    literal=json.dumps(term,ensure_ascii=False)
    query = f"""
    PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    
    SELECT
      ?uri
      ?label
      ?label_language
      ?graph
      ?definition
      ?definition_language
    WHERE {{
      GRAPH ?graph {{
        ?uri skos:prefLabel ?label .
    
        FILTER(LANGMATCHES(LANG(?label), "en"))
    
        OPTIONAL {{
          ?uri skos:definition ?defNode .
    
          OPTIONAL {{
            ?defNode rdf:value ?defText .
            FILTER(LANGMATCHES(LANG(?defText), "en"))
          }}
    
          BIND(
            IF(
              isLiteral(?defNode) &&
              LANGMATCHES(LANG(?defNode), "en"),
              ?defNode,
              ?defText
            )
            AS ?definition
          )
    
          BIND(
            LANG(?definition)
            AS ?definition_language
          )
        }}
    
        BIND(
          LANG(?label)
          AS ?label_language
        )
    
        FILTER(
          CONTAINS(
            LCASE(STR(?label)),
            LCASE({literal})
          )
        )
      }}
    }}
    ORDER BY LCASE(STR(?label)) ?uri ?graph ?definition
    LIMIT 2000
    """
    
    response = requests.get(
        FUSEKI_ENDPOINT,
        params={"query": query},
        headers={"Accept": "application/sparql-results+json"},
        timeout=30
    )
    
    response.raise_for_status()
    
    data = response.json()
    results = []
    
    for row in data["results"]["bindings"]:
        item = {
            "uri": row["uri"]["value"],
            "label": row["label"]["value"],
            "label_language": row.get(
                "label_language", {}
            ).get("value"),
            "graph": row["graph"]["value"],
            "definition": row.get(
                "definition", {}
            ).get("value"),
            "definition_language": row.get(
                "definition_language", {}
            ).get("value")
        }
    
        term_lower = term.lower()
        label_lower = item["label"].lower()
    
        score = 0
        match_type = "partial"
    
        # Lexical match
        if label_lower == term_lower:
            score = 100
            match_type = "exact"
    
        elif label_lower.startswith(term_lower):
            score = 80
            match_type = "starts_with"
    
        elif term_lower in label_lower:
            score = 60
            match_type = "contains"
    
        # Vocabulary priority
        graph = item["graph"]
    
        if graph == "http://aims.fao.org/aos/agrovoc/":
            score += 10
    
        elif graph == "https://lod.nal.usda.gov/nalt":
            score += 5
    
        elif graph == "http://www.yso.fi/onto/yso":
            score += 2
    
        item["score"] = score
        item["match_type"] = match_type
    
        results.append(item)
    
    # Highest score first
    # Stable definition and result ordering; preserve legacy JSON array.
    grouped={}
    for item in results:
        key=(item["uri"],item["graph"],item["label"],item["label_language"])
        old=grouped.get(key)
        if old is None or (not old["definition"] and item["definition"]) or (old["definition"] and item["definition"] and (item["definition_language"] or "",item["definition"]) < (old["definition_language"] or "",old["definition"])):
            grouped[key]=item
    results=sorted(grouped.values(),key=lambda x:(-x["score"],x["uri"],x["graph"],x["label"]))
    response=jsonify(results[:50])
    response.headers["X-Vocabulary-Response-Id"]=str(uuid.uuid4())
    return response




# Phase F is opt-in. The legacy search remains independent of model availability.
import hmac
from threading import BoundedSemaphore
from semantic_service import run as semantic_run
_semantic_slots=BoundedSemaphore(1)

@app.post("/semantic/<operation>")
def semantic(operation):
    if os.getenv("SEMANTIC_ENABLED","false").lower()!="true":
        return jsonify({"status":"NOT_CHECKED","reason":"Phase F service disabled"}),503
    secret=os.getenv("SEMANTIC_API_TOKEN")
    if secret and not hmac.compare_digest(request.headers.get("X-Semantic-Token",""),secret):
        return jsonify({"error":"Unauthorized"}),401
    if request.content_length is None or request.content_length>256*1024:
        return jsonify({"error":"Request body must be at most 256 KiB"}),413
    if not _semantic_slots.acquire(blocking=False):
        return jsonify({"status":"NOT_CHECKED","reason":"Semantic worker busy; retry later"}),429
    try:
        try:
            return jsonify(semantic_run(operation,request.get_json(silent=True),FUSEKI_ENDPOINT))
        except (ValueError,TypeError) as exc:
            return jsonify({"error":str(exc)}),400
    finally:
        _semantic_slots.release()
