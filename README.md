# SkosmosAPI — Phase F semantic analysis
The existing `/search?term=wheat` array contract remains unchanged. New read-only computations are exposed via POST /semantic/{operation}; the companion petrilinna/skosmos-mcp repository exposes them as MCP tools. This server does not decide source-field equivalence.

## Rahti deployment
1. Build the new Dockerfile from this revision; keep the existing Fuseki endpoint. A CPU-only embedding runtime is installed by default (INSTALL_SEMANTIC_EMBEDDINGS=1); set it to 0 for graph-only development. Allow for a larger container image and memory; start with 2 CPU and 3–4 GiB RAM and monitor actual usage/quotas. These are starting suggestions, not measured requirements.
2. The recommended fixed model is sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2, at the verified upstream repository revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 (https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/commit/e8f8c211226b894fcb81acc59f3b34ba3efd5f42). The service uses safetensors, CPU, normalized embeddings and no remote code. Model revision may be overridden only with a full commit SHA. No model download has been verified by the offline tests.
3. For an offline runtime, build with SEMANTIC_PRELOAD_MODEL=1 (downloads the pinned model at image build time; needs egress) or populate HF_HOME in an authorized init job with that exact revision. Set SEMANTIC_LOCAL_ONLY=true (default). Alternatively allow model download at runtime with SEMANTIC_LOCAL_ONLY=false and persistent writable HF_HOME; warm up manually, since first load can exceed an HTTP timeout.
4. Set SEMANTIC_ENABLED=true on the API deployment only when ready to test. Prefer internal service access rather than a public route for expensive operations. Optionally require a shared secret via SEMANTIC_API_TOKEN in both API and MCP deployments (set through Rahti Secrets, never commit it). MCP itself remains unauthenticated until separately secured; restrict its route to intended users, or use authentication/rate limiting at ingress. Only one semantic request per worker; 256 KiB body limit, max 25 ranking candidates, graph/query limits. The legacy search is not gated by this flag.
5. Update and restart skosmos-mcp; SEMANTIC_API points to this API's /semantic root, preferably the internal service. Existing FLASK_API and SPARQL_API stay unchanged. Align FUSEKI_ENDPOINT and SPARQL_API exactly for graph provenance. The digest of the URI identifies configuration, not the underlying RDF content. Check /health and the legacy search after redeploy.
6. Reload MCP tools in the plugin. First call getSemanticModelInfo, then calculateTextSimilarity(kala, ahven), calculateTextSimilarity(kala, tulivuori); repeat with Finnish/English equivalents. Inspect measured results, model metadata, truncation and response IDs rather than assuming scores. Try calculateConceptDistance with actual URIs and graphs returned by searchExact/searchConcepts (same named graph).

## Routes and request bodies
- model-info: {}
- text-similarity: {text_a, text_b}
- hierarchy: {uri, graph, max_depth:12}
- distance: {uri_a,graph_a,uri_b,graph_b,max_depth:12,include_ic:false}
- rank: {query,candidates:[{uri,graph,response_id,label,definition,label_language,definition_language},...]}
- search: {query,top_k:10} (requires optional offline index)

Success envelopes include operation, exact inputs, input/result digest, service version, server-issued UUID and result. Status MEASURED means executed, not verified meaning. A disabled/down service is NOT_CHECKED. Text scoring uses actual supplied label plus definition (or explicitly label alone); scores are cosine (-1..1), NOT probabilities. Record model truncation. Ranked results are recommendations, not automatically selected URI links. No raw observation values should be supplied. Graph scoring uses asserted direct skos:broader/inverse skos:narrower in one graph; assumes no cross-graph links, and ignores skos:related. Ancestor path is shortest via a common ancestor, not unrestricted undirected shortest path. Wu-Palmer uses max over common ancestors, longest root depth (root=1), and distances through the common ancestor. Cycles, missing start IRIs, incomplete bounds or different graphs are NOT_CHECKED; complete missing common ancestor is NO_PATH, never a fake zero. Resnik/Lin opt-in use -ln(typed descendants including self / typed concepts in named graph); not corpus frequencies and not comparable across different graphs. Undefined Lin is null. IC queries are bounded by timeout and ancestor count; scope is explicit.

## F8 optional index (do not run against all graphs until resources approved)
Export the desired immutable vocabulary dataset on your own infrastructure, verify its digest/attestation, and produce UTF-8 JSON Lines rows with uri, graph, label, definition (or null), label_language, definition_language. Preserve actual SKOS labels/definitions and graph URIs; use one chosen language/definition policy and deduplicate. Example SPARQL pattern inside GRAPH ?graph: ?uri skos:prefLabel ?label, OPTIONAL { ?uri skos:definition ?definition } (also handle rdf:value as existing search does). Page deterministically against a frozen export and verify counts independently. Use actual export bytes; do not claim all vocabulary concepts are included if the export is a subset.
Build to a fresh directory:
```
python vector_index.py exported_concepts.jsonl /path/to/NEW_index --snapshot sha256:<actual_frozen_export_digest> --attestation '<actual evidence locator>'
```
This uses the pinned model and writes float32 NumPy memory-mapped vectors, JSONL evidence and SHA-256 manifest. Mount as a read-only immutable directory (PVC), set SEMANTIC_INDEX_DIR, then use searchSemanticConcepts. Exact cosine scan is a first baseline, not a low-latency ANN production index; test resource/storage/time at corpus scale. The full index has NOT been built by the offline tests. Model/revision mismatch or tampering yields NOT_CHECKED. Version/attestation are operator evidence, not independent full-export verification. The existing lexical search remains available.

## Test
`python -m unittest discover -v` uses synthetic graph vectors and mocked HTTP/Flask (not a live embedding benchmark). For a real comparison, run the calls above on deployed services, retain exact responses and verify model/version/frozen dataset evidence.

### F9 matrix endpoint
The same opt-in semantic runtime supports POST /semantic/matrix:
`{"texts_a":["air temperature","relative humidity","volcano"],"texts_b":null}`.
Use 1–20 unique strings per axis; texts_b null for square, list for cross-dataset
rectangular matrix. Overlapping texts are encoded once per request. Truncated
pairs return null; actual model metadata, flags and response digest are returned.
This is topical cosine, not a mapping correctness probability. Rebuild/redeploy
the image with existing F model/cache configuration and test through MCP; no new
environment variables or database are needed for matrix operation.
