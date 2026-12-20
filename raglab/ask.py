"""Ask a question from the command line.

    python -m raglab.ask "Can I appeal a Lok Adalat award?"
    python -m raglab.ask --retrieve-only "..."      (free, no API key: searches with the question as written)
"""
import argparse

from raglab import pipeline
from raglab.config import CHUNKING, METHOD, TOP_K
from raglab.retrieval import Retriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--retrieve-only", action="store_true")
    args = parser.parse_args()
    retriever = Retriever(CHUNKING)
    if args.retrieve_only:
        for chunk in retriever.search_sections(args.question, METHOD, TOP_K):
            print(chunk.text.splitlines()[0])
        return
    planned = pipeline.plan(args.question)
    chunks = pipeline.retrieve(retriever, args.question, planned)
    result = pipeline.answer(args.question, planned, chunks)
    print(result.answer)
    for chunk in pipeline.cited(result, chunks):
        print(f"- {chunk.text.splitlines()[0]}")


if __name__ == "__main__":
    main()
