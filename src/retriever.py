"""
retriever.py
------------
The retrieval half of the RAG system. Two layers, applied together:

1. STRUCTURED FILTER (hard constraints): year, telescope/facility,
   discovery method, spectral class, radius range -- parsed out of the
   query by query_parser.py. These are exact, database-style filters,
   which is what you want for "discovered in 2014" (a fuzzy semantic
   match on "2014" is the wrong tool for that).

2. SEMANTIC RANKING (soft relevance): TF-IDF + cosine similarity over
   the natural-language sentence for each planet, so the free-text part
   of a query ("roughly the size of Earth", "hot Jupiter", etc.) still
   contributes to ranking even when it wasn't caught by a structured
   filter above.

This mirrors a common production pattern: filter first on the fields
you can trust as exact metadata, then rank what's left by embedding
similarity. (A drop-in swap for the TF-IDF vectorizer here would be a
sentence-transformer encoder + FAISS index, if you have GPU/network
access to pull the model down -- the interface below stays identical.)
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from query_parser import parse_query


class ExoplanetRetriever:
    def __init__(self, documents, metadata):
        self.documents = documents
        self.metadata = metadata
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.doc_matrix = self.vectorizer.fit_transform(documents)

    def _passes_filters(self, meta, filters):
        if "year" in filters and meta["_disc_year_num"] != filters["year"]:
            return False
        if "year_range" in filters:
            y = meta["_disc_year_num"]
            if y is None or not (filters["year_range"][0] <= y <= filters["year_range"][1]):
                return False
        if "facility" in filters:
            if filters["facility"] not in meta["_disc_facility_lower"]:
                return False
        if "method" in filters:
            if filters["method"] not in meta["_discoverymethod_lower"]:
                return False
        if "spectral_class" in filters:
            if meta["_st_spectype_class"] != filters["spectral_class"]:
                return False
        if "radius_range" in filters:
            r = meta["_pl_rade_num"]
            if r is None or not (filters["radius_range"][0] <= r <= filters["radius_range"][1]):
                return False
        return True

    def retrieve(self, query, top_k=5):
        """Returns a list of dicts: {document, metadata, score, matched_filters}
        sorted by relevance, restricted to rows passing all detected
        structured filters. Falls back to pure semantic ranking (ignoring
        filters) if the filters eliminate every row -- better to show the
        closest matches than nothing.
        """
        filters = parse_query(query)
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.doc_matrix).flatten()

        candidate_idx = [i for i, m in enumerate(self.metadata) if self._passes_filters(m, filters)]
        used_filters = filters
        if not candidate_idx:
            candidate_idx = list(range(len(self.metadata)))
            used_filters = {}

        ranked = sorted(candidate_idx, key=lambda i: sims[i], reverse=True)[:top_k]
        results = []
        for i in ranked:
            results.append({
                "document": self.documents[i],
                "metadata": self.metadata[i],
                "score": float(sims[i]),
            })
        return results, used_filters
