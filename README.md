# NASA Exoplanet Explorer — Structured-Data RAG

A retrieval-augmented question-answering system over exoplanet data from
the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/).
Instead of retrieving from prose documents, this retrieves from a vector
store built out of **structured rows** (one confirmed planet per row),
each converted into a natural-language sentence.

Example:

```
> Which exoplanets were discovered by the Kepler telescope in 2014 that are roughly the size of Earth?

Found 2 exoplanet(s) matching: discovered in 2014, found via Kepler, with a radius between 0.8 and 1.25 Earth radii.

- Kepler-186c: discovered 2014 via Transit (Kepler); radius ≈ 1.25 R⊕  [relevance 0.25]
- Kepler-186f: discovered 2014 via Transit (Kepler); radius ≈ 1.17 R⊕  [relevance 0.22]
```

## Architecture

```
data/exoplanets_sample.csv   curated offline sample (83 real, published planets)
data/exoplanets.csv          live pull from the archive (created on demand)
src/fetch_data.py            TAP API query -> CSV, with fallback to the sample
src/build_corpus.py          row -> natural-language sentence ("Kepler-186f is...")
src/query_parser.py          NL question -> structured filters (year, telescope,
                              discovery method, spectral class, radius range)
src/retriever.py             structured filter (hard constraint) + TF-IDF cosine
                              similarity (soft ranking) over the sentence corpus
src/rag_pipeline.py          ties it together, synthesizes a grounded answer
app.py                       CLI: interactive REPL or one-shot query
```

### Why filter *and* embed?

Pure semantic search is the wrong tool for "discovered in 2014" — a TF-IDF or
embedding model has no reliable notion of numeric equality or ranges, and
will happily rank 2013 or 2015 planets similarly to 2014 ones. So the
pipeline parses out anything that's really a database-style constraint
(exact year, year range, telescope, discovery method, spectral class,
radius range) and applies it as a hard filter first. Whatever's left over
in the query (tone, phrasing, implicit similarity) still gets ranked by
TF-IDF cosine similarity over the generated sentences. If the filters are
too strict and eliminate every row, the system falls back to pure semantic
ranking across the whole corpus rather than returning nothing.

This is the same filter-then-rank pattern used in production RAG systems
that mix metadata stores with vector search (e.g. a Pinecone/Weaviate
metadata filter combined with a similarity query).

### Swapping in real embeddings

The retriever's interface (`ExoplanetRetriever.retrieve(query, top_k)`) is
decoupled from the vectorizer choice. TF-IDF is used here because it needs
no downloaded model and no GPU, so it always works offline. If you want
denser semantic understanding, drop in Sentence-BERT + FAISS exactly like
your semantic-search-engine project: replace `TfidfVectorizer` +
`cosine_similarity` in `retriever.py` with a `SentenceTransformer.encode()`
call and a FAISS `IndexFlatIP`, and leave everything else (query parsing,
filtering, answer synthesis) untouched.

### Swapping in a real LLM for generation

`rag_pipeline.py`'s `_synthesize_answer` currently builds the answer directly
from retrieved rows (deterministic, zero hallucination risk, free). To use
an LLM for more natural prose, pass the same `results` list as context in a
prompt to any model API (Claude, Gemini Flash, etc.) and ask it to summarize
only from the given facts — the retrieval layer doesn't need to change.

## Data note

The **live TAP query** in `fetch_data.py` is fully functional ADQL against
`pscomppars` (the archive's single-row-per-confirmed-planet table) and will
pull all ~6,300 confirmed planets when you run it with normal internet
access:

```
https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,disc_year,discoverymethod,disc_facility,pl_rade,pl_bmasse,pl_orbper,st_spectype,st_teff,sy_dist+from+pscomppars&format=csv
```

The bundled `data/exoplanets_sample.csv` (83 planets) is a curated set of
real, published exoplanets — used so the demo runs immediately without a
network dependency, following the same graceful-degradation pattern as your
other projects.

## Usage

```bash
pip install -r requirements.txt

# Interactive
python app.py

# One-shot
python app.py "Show me gas giants found by direct imaging"

# Rebuild data/exoplanets.csv from the live archive
python src/fetch_data.py
```

## Extending this

- Add more structured filters (mass range, orbital period, distance from
  Earth) — same pattern as `radius_range` in `query_parser.py`.
- Add an evaluation harness (Precision@K against a hand-labeled query set),
  matching the eval approach in your semantic search engine project.
- Swap TF-IDF for BGE-M3 or Sentence-BERT embeddings + FAISS for denser
  semantic matching on more subjective queries ("potentially habitable",
  "similar to our solar system").
