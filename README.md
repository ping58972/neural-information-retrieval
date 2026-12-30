# Neural Information Retrieval

A dense search benchmark for an outdoor equipment inventory. It compares a trainable PyTorch bi-encoder, lexical retrieval, and two FAISS index designs.

![Project workflow](artifacts/workflow.png)

## How it works

1. Sample query–positive–negative triplets from training inventory. A shared encoder mean-pools learned token embeddings, projects them, and normalizes the resulting vectors.
2. Optimize `max(0, 0.35 - cos(query, positive) + cos(query, negative))` with AdamW. Fit the vocabulary and encoder on training examples, then encode held-out documents and rephrased queries.
3. Compare BM25, FAISS `IndexFlatIP`, and `IndexIVFFlat`. The IVF index has eight lists, and `nprobe` controls how many lists are visited. Compare relevance-based nDCG and exact-neighbor recall separately.

## Skills and technologies

| Skill or technology | Application | Evidence |
| --- | --- | --- |
| PyTorch and representation learning | Train a shared-weight bi-encoder with cosine triplet loss and AdamW | [Encoder and sampler](encoder.py) |
| FAISS and vector search | Build exact inner-product and inverted-file indexes over float32 unit vectors | [Retrieval code](retrieve.py), [full-probe test](test_project.py) |
| NumPy and performance measurement | Export numeric arrays across processes and time warmed FAISS search calls | [Benchmark](benchmark.py), [timings](artifacts/results.json) |
| Held-out search evaluation and BM25 | Compare lexical retrieval, nDCG and top-10 exact-neighbor recall | [Fixture](inventory.py), [query-level rankings](artifacts/results.json) |
| Python CLI and unittest | Run the experiment and verify behavior | [Benchmark](benchmark.py), [tests](test_project.py) |
| Matplotlib, JSON, and FFmpeg | Produce figures, machine-readable evidence, and a silent walkthrough | [Media renderer](media.py), [output](artifacts/results.json), [video](artifacts/demo.mp4) |

## Benchmark results

Training used 24 queries and 64 documents. The test contains 16 query paraphrases and 320 indexed documents. Training triplet loss fell from 0.268 to 0.000.

| Method | Mean nDCG@10 | Exact-neighbor recall@10 |
| --- | ---: | ---: |
| BM25 | 0.313 | — |
| FAISS Flat IP | 1.000 | 1.000 |
| IVF, nprobe=1 | 1.000 | 0.938 |
| IVF, nprobe=4 | 1.000 | 1.000 |
| IVF, nprobe=8 | 1.000 | 1.000 |

The figure reports median search time per batch of 16 already encoded queries over 35 calls on an Apple M4 CPU. Timings exclude model encoding and index construction.

![Measured benchmark results](artifacts/results.png)

- [Full benchmark results and case-level evidence](artifacts/results.json)
- [Silent 15-second walkthrough](artifacts/demo.mp4)

## Run locally

The published run used Python 3.12 on an Apple M4 CPU. Example data is included.

```bash
git clone https://github.com/ping58972/neural-information-retrieval.git
cd neural-information-retrieval
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
```

The benchmark writes JSON and PNG figures to `artifacts/`. Add `--video` to the benchmark command to rebuild the silent MP4 with FFmpeg.


## Scope and interpretation

Held-out documents and query wordings share categories with training. Inventory text is templated, and binary relevance uses category membership. The small index and compact encoder make this a controlled CPU demonstration.

This portfolio adaptation was prepared with AI assistance. Its examples and measurements were produced for this repository.
