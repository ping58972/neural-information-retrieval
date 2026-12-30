"""Audit dense retrieval quality and the FAISS nprobe trade-off."""
import argparse
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from statistics import mean, median
from time import perf_counter

from inventory import build_fixture
from media import publish
from retrieve import BM25, build_indexes


def benchmark():
    _, train_queries, test_queries = build_fixture()
    # Isolate native OpenMP runtimes bundled by PyTorch and FAISS.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "embeddings.npz"
        subprocess.run([sys.executable, str(Path(__file__).with_name("encoder.py")), str(path)],
                       check=True)
        with np.load(path, allow_pickle=False) as data:
            doc_ids = data["doc_ids"].tolist()
            documents = data["texts"].tolist()
            exact, ivf = build_indexes(data["corpus_vectors"])
            query_vectors = data["query_vectors"]
            history = data["loss"].tolist()
            train_documents = int(data["train_documents"])
    query_texts = [text for _, text in test_queries]
    lexical = BM25(documents)
    k = 10
    runs = {"BM25": [lexical.search(query, k) for query in query_texts]}
    timings = {}
    for name, index, probes in (("Flat IP", exact, None), ("IVF nprobe=1", ivf, 1),
                                ("IVF nprobe=4", ivf, 4), ("IVF nprobe=8", ivf, 8)):
        if probes is not None:
            ivf.nprobe = probes
        _, indices = index.search(query_vectors, k)
        runs[name] = [[int(value) for value in row if value >= 0] for row in indices]
        durations = []
        for _ in range(35):
            start = perf_counter()
            index.search(query_vectors, k)
            durations.append((perf_counter() - start) * 1e6)
        timings[name] = median(durations)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, k + 1))
    rows = []
    for i, (topic, text) in enumerate(test_queries):
        results = {}
        exact_set = set(runs["Flat IP"][i])
        for method, ranked in runs.items():
            ordered = [doc_ids[index] for index in ranked[i]]
            gain = sum(1 / math.log2(rank + 1) for rank, key in enumerate(ordered, 1)
                       if key.split("/")[0] == topic)
            results[method] = {"ranking": ordered, "ndcg_at_10": gain / ideal,
                               "exact_neighbor_overlap_at_10": len(exact_set.intersection(ranked[i])) / k}
        rows.append({"query": text, "topic": topic, "methods": results})
    ndcg = {method: mean(row["methods"][method]["ndcg_at_10"] for row in rows) for method in runs}
    overlap = {method: mean(row["methods"][method]["exact_neighbor_overlap_at_10"] for row in rows)
               for method in timings}
    return {
        "summary": {"train_queries": len(train_queries), "train_documents": train_documents,
                    "test_queries": len(test_queries), "indexed_test_documents": len(doc_ids),
                    "first_triplet_loss": history[0], "last_triplet_loss": history[-1],
                    "mean_ndcg_at_10": ndcg, "flat_neighbor_recall_at_10": overlap,
                    "median_search_us_per_16_query_batch": timings},
        "training_loss": history, "per_query": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    report = benchmark()
    summary = report["summary"]

    def draw(ax):
        for method, latency in summary["median_search_us_per_16_query_batch"].items():
            overlap = summary["flat_neighbor_recall_at_10"][method]
            ax.scatter(latency, overlap, s=76)
            dy = -23 if method == "IVF nprobe=8" else 8
            dx = -38 if method == "IVF nprobe=8" else 0
            ax.annotate(method, (latency, overlap), xytext=(dx, dy),
                        textcoords="offset points", fontsize=10, ha="center")
        ax.margins(x=0.20)
        ax.set(xlabel="Median FAISS search time (µs per batch of 16 queries)",
               ylabel="Recall of Flat top-10 neighbors", ylim=(0, 1.15))

    publish(
        report, "Neural information retrieval",
        [("Sample triplets", "Pair intent text with matching inventory and a different category."),
         ("Train and encode", "Learn unit-normalized embeddings with a PyTorch cosine margin."),
         ("Benchmark indexes", "Compare BM25 and exact and approximate FAISS results.")],
        "FAISS latency and exact-neighbor recall", draw,
        "Higher nprobe searches more inverted lists. Neighbor recall measures index agreement, while nDCG measures ranking against relevance labels.",
        make_video=args.video,
    )


if __name__ == "__main__":
    main()
