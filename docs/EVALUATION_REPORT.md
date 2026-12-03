# Retrieval evaluation

Measured on an AMD Ryzen 5 7430U with Python 3.12.16, CPU PyTorch, and two OpenMP and MKL threads. The synthetic-1 dataset contains 16 passages and 20 queries, with two queries judged to have zero relevant documents. Results use Top-5 and L2-normalized 384-dimensional MiniLM vectors at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

| Method | Precision@5 | Recall@5 | Hit rate@5 | MRR@5 | nDCG@5 | Mean ms | Median ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Keyword | 0.190 | 0.889 | 0.800 | 0.725 | 0.827 | 0.168 | 0.166 | 0.221 |
| TF-IDF | 0.200 | 0.944 | 0.850 | 0.725 | 0.842 | 2.090 | 2.058 | 2.327 |
| BM25 | 0.200 | 0.944 | 0.850 | 0.750 | 0.862 | 0.252 | 0.250 | 0.345 |
| NumPy cosine | 0.210 | 1.000 | 0.900 | 0.875 | 0.979 | 14.389 | 14.328 | 15.516 |
| FAISS cosine | 0.210 | 1.000 | 0.900 | 0.875 | 0.979 | 14.641 | 13.991 | 17.827 |
| Hybrid RRF | 0.210 | 1.000 | 0.900 | 0.850 | 0.959 | 17.948 | 16.480 | 22.201 |

Cold model load plus the first encoding took **5.76 s**. FAISS added 16 precomputed vectors in **0.145 ms**. The table excludes HTTP transfer, parsing, and document embedding. Dense timings include query encoding. Each method ran one unmeasured warm-up query before the measured queries. At 20 samples, P95 is a descriptive timing for this run.

Precision divides by five even if a method returns fewer hits. Recall and nDCG are averaged over queries with at least one relevant judgment. Precision, hit rate, and MRR include all 20 queries, assigning zero credit where there is no relevant hit. Evaluation keeps the first occurrence of each document in passage rank order. nDCG uses exponential gain `2^grade − 1` and log-base-2 discount. Dense retrieval can return unrelated candidates when no relevant document exists. The benchmark uses the default cosine threshold.

NumPy and FAISS produced identical aggregate metrics. Dense retrieval returned every judged relevant document within the first five on this corpus. Hybrid matched dense recall and placed the first relevant result later on average. BM25 ranked exact code `AX-417` first. The real-model experiment assigned cosine 0.8873 to a statement and its negation, demonstrating that related wording can produce close vectors even when the meaning differs in a consequential way.

This is a small English synthetic benchmark. Treat its scores as a reproducible demonstration on these labels. The dashboard exports query-level rankings and metrics. Reproduce using `python -m experiments.real_model` with the pinned model cache.
