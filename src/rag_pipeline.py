"""
rag_pipeline.py
---------------
Ties retrieval to generation. The "generation" step here is a grounded
template synthesis directly over the retrieved rows (fast, free,
deterministic, and impossible to hallucinate facts with) -- but the
function is written so you can swap in a real LLM call with zero
changes to the retrieval layer: just replace `_synthesize_answer`'s body
with a call to your model of choice, passing it the same retrieved
context. That's the whole point of the RAG split: retrieval stays fixed,
generation is a pluggable component.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fetch_data import load_dataset
from build_corpus import build_corpus
from retriever import ExoplanetRetriever


class ExoplanetRAG:
    def __init__(self):
        rows = load_dataset()
        self.documents, self.metadata = build_corpus(rows)
        self.retriever = ExoplanetRetriever(self.documents, self.metadata)

    def query(self, question, top_k=5):
        results, used_filters = self.retriever.retrieve(question, top_k=top_k)
        answer = self._synthesize_answer(question, results, used_filters)
        return {
            "question": question,
            "detected_filters": used_filters,
            "results": results,
            "answer": answer,
        }

    def _synthesize_answer(self, question, results, used_filters):
        if not results:
            return "No matching exoplanets found in the current dataset."

        lines = []
        if used_filters:
            desc_bits = []
            if "year" in used_filters:
                desc_bits.append(f"discovered in {used_filters['year']}")
            if "year_range" in used_filters:
                lo, hi = used_filters["year_range"]
                desc_bits.append(f"discovered between {lo} and {hi}")
            if "facility" in used_filters:
                desc_bits.append(f"found via {used_filters['facility'].title()}")
            if "method" in used_filters:
                desc_bits.append(f"detected by {used_filters['method']}")
            if "spectral_class" in used_filters:
                desc_bits.append(f"orbiting a {used_filters['spectral_class']}-type star")
            if "radius_range" in used_filters:
                lo, hi = used_filters["radius_range"]
                desc_bits.append(f"with a radius between {lo:g} and {hi:g} Earth radii")
            lines.append(f"Found {len(results)} exoplanet(s) matching: " + ", ".join(desc_bits) + ".")
        else:
            lines.append(f"No exact structured filters detected; showing the {len(results)} "
                          f"most semantically relevant planets to your question.")

        lines.append("")
        for r in results:
            m = r["metadata"]
            name = m.get("pl_name", "?")
            year = m.get("disc_year", "?")
            radius = m.get("pl_rade", "?")
            method = m.get("discoverymethod", "?")
            facility = m.get("disc_facility", "?")
            lines.append(f"- {name}: discovered {year} via {method} ({facility}); "
                          f"radius \u2248 {radius} R\u2295  [relevance {r['score']:.2f}]")
        return "\n".join(lines)


if __name__ == "__main__":
    rag = ExoplanetRAG()
    demo_query = "Which exoplanets were discovered by the Kepler telescope in 2014 that are roughly the size of Earth?"
    result = rag.query(demo_query)
    print("QUERY:", result["question"])
    print("DETECTED FILTERS:", result["detected_filters"])
    print()
    print(result["answer"])
