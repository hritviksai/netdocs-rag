"""
Phase 3 (Part 3): Retrieval Evaluation Benchmark (Dense vs BM25 vs Hybrid).

Measures Hit Rate@1 and Hit Rate@3 across 15 realistic networking questions
so we have hard numbers to back up our architecture choices in interviews.
"""

import json
import os
import sys
from pathlib import Path

# Allow importing from project root when run as `python eval/evaluate.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient

from phase3_hybrid_query import (
    DENSE_MODEL,
    QDRANT_PATH,
    SPARSE_MODEL,
    hybrid_search,
)

TEST_FILE = Path(__file__).parent / "test_questions.json"


def evaluate_mode(
    mode: str,
    cases: list[dict],
    client: QdrantClient,
    dense_model: TextEmbedding,
    sparse_model: SparseTextEmbedding,
) -> dict:
    hits_at_1 = 0
    hits_at_3 = 0
    misses: list[str] = []

    for case in cases:
        results = hybrid_search(
            client, dense_model, sparse_model, case["question"], top_k=3, mode=mode
        )
        matched_ranks = [
            idx
            for idx, r in enumerate(results)
            if r.payload["source"] == case["expected_source"]
            and r.payload["section"] == case["expected_section"]
        ]
        if matched_ranks:
            if matched_ranks[0] == 0:
                hits_at_1 += 1
            hits_at_3 += 1
        else:
            misses.append(case["question"])

    total = len(cases)
    return {
        "mode": mode,
        "hit_1": hits_at_1 / total,
        "hit_3": hits_at_3 / total,
        "hits_at_1": hits_at_1,
        "hits_at_3": hits_at_3,
        "total": total,
        "misses": misses,
    }


def main() -> None:
    cases = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    dense_model = TextEmbedding(model_name=DENSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    client = QdrantClient(path=QDRANT_PATH)

    try:
        print(f"Evaluating {len(cases)} benchmark questions...\n")
        print(f"{'Mode':<10} | {'Hit@1':<15} | {'Hit@3':<15}")
        print("-" * 46)

        for mode in ("dense", "bm25", "hybrid"):
            res = evaluate_mode(mode, cases, client, dense_model, sparse_model)
            print(
                f"{res['mode'].upper():<10} | "
                f"{res['hits_at_1']}/{res['total']} ({res['hit_1']*100:5.1f}%) | "
                f"{res['hits_at_3']}/{res['total']} ({res['hit_3']*100:5.1f}%)"
            )
            if res["misses"]:
                for m in res["misses"]:
                    print(f"   [Miss @3]: {m}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
