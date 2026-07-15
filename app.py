"""
app.py
------
Interactive command-line interface for the exoplanet RAG system.

Usage:
    python app.py                      # interactive mode
    python app.py "your question here" # one-shot mode
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from rag_pipeline import ExoplanetRAG

EXAMPLES = [
    "Which exoplanets were discovered by the Kepler telescope in 2014 that are roughly the size of Earth?",
    "Show me gas giants found by direct imaging",
    "What planets orbit M-type stars and were found using radial velocity?",
    "Any Earth-sized planets discovered by TESS since 2020?",
]


def main():
    print("Loading NASA Exoplanet Archive data and building the retrieval index...\n")
    rag = ExoplanetRAG()
    print(f"Ready. Corpus size: {len(rag.documents)} planets.\n")

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        result = rag.query(question)
        print(result["answer"])
        return

    print("Type a question about exoplanets, or 'examples' to see sample queries, or 'quit' to exit.\n")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            break
        if question.lower() == "examples":
            for ex in EXAMPLES:
                print(" -", ex)
            print()
            continue

        result = rag.query(question)
        print()
        print(result["answer"])
        print()


if __name__ == "__main__":
    main()
