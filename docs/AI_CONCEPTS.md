# Retrieval and AI experiments

Run the examples from the repository root. [Running instructions](RUNNING_INSTRUCTIONS.md)

| Concept | Mechanism and practical check | Common mistake |
|---|---|---|
| Tokenization | The lexical tokenizer case-folds text and preserves joined identifiers like `AX-417`. The model tokenizer splits text into learned word pieces. Stop words, stemming, and lemmatization can reduce lexical variation, at the risk of removing useful terms or distinctions. | Applying a lexical stemmer to embedding input can remove context the encoder expects. |
| Sparse representations | In bag-of-words, a text is a vocabulary-length vector with counts in a few columns. An inverted index maps terms to documents. Our small corpus scores token counts directly. | Treating word order, negation, or paraphrasing as inherently represented by bags of words. |
| Vector geometry | A scalar has one value, a vector has ordered values, and a matrix can stack vectors as rows. L1 is `sum(abs(x))`. L2 is `sqrt(sum(x²))`. Normalize by dividing by the corresponding nonzero norm. | Normalizing a zero vector or comparing different embedding dimensions. |
| Similarity and distance | Dot product is `sum(a[i] * b[i])`. Cosine divides dot product by both L2 norms. Euclidean is the L2 norm of the difference, and Manhattan is the L1 norm of the difference. Orthogonal nonzero vectors have zero dot product. | Interpreting cosine as probability or assuming raw dot product is insensitive to magnitude. |
| Dense representations | Word2Vec and GloVe assign static word vectors using statistical context. BERT uses contextual representations, and Sentence-BERT-style models pool contextual token representations into sentence vectors. MiniLM uses a pretrained encoder fine-tuned with contrastive learning, which increases alignment for matching pairs relative to other pairs. | Mixing model revisions or claiming that a close pair entails factual agreement. |
| TF-IDF | `tf * (log((1+N)/(1+df)) + 1)`, followed by L2 normalization in the experiment. A rare identifier gets more weight than a term common across passages. | Comparing libraries with different smoothing, preprocessing, or normalization and expecting the same scores. |
| BM25 | For each query term, multiply smoothed IDF by `tf*(k1+1)/(tf+k1*(1-b+b*len/avglen))`. The denominator controls saturation and length normalization. | Treating repeated occurrences as a linear relevance gain or treating BM25 scores as probabilities. |
| Exact and approximate search | NumPy and FAISS Flat score every candidate. A scan costs about `O(Nd)` before ranking, storing `O(Nd)` values. HNSW traverses a layered neighbor graph, IVF searches selected partitions, and product quantization compresses vectors into codes. | Comparing ANN recall against exact neighbors with human-judged relevance recall. They answer different questions. |
| Hybrid and reranking | RRF sums `1/(k+rank)` over lexical and semantic candidate lists. A cross-encoder instead jointly reads the query and each candidate and can improve early precision at extra CPU cost. | Adding raw BM25 and cosine scores or assuming fusion and reranking improve every query. |
| Evaluation | Precision@K counts relevant hits per K slots. Recall@K divides by known relevant items. Hit Rate@K measures queries with any hit, MRR averages reciprocal first-hit rank, and nDCG discounts graded gains by rank and normalizes by ideal DCG. MAP averages average precision across queries. | Mixing chunk rankings and document judgments, or tuning on the same queries used for a generalization claim. |
| Retrieval for RAG | A retrieval system provides passages that a later generator can use as context. Corpus, chunking, and ranking determine which source information is available to the generator. | Expecting generation to reliably recover evidence that retrieval never surfaced. |

## Hands-on sequence

1. Run `python -m experiments.fundamentals`. Predict the norms and dot product for `[1,2,2]` and `[2,0,0]`, then compare to NumPy.
2. In the same script, inspect identical, opposite, orthogonal, scaled, and zero-vector cases. Change the query and compare manual TF-IDF with scikit-learn.
3. Inspect the keyword and BM25 scores for Docker passages. Change a passage's length or repetition count to see where rankings diverge.
4. Run `python -m experiments.real_model` with the cached weights. Inspect scores for a paraphrase, unrelated text, negation, and close identifiers. Compare FAISS and NumPy via the integration test and benchmark.
5. Change the RRF constant or candidate depth in the dashboard and inspect source ranks. Review the report's per-query metrics, including queries with no relevant documents.

Vector lengths and times can be inspected in Embedding Playground. The benchmark tests the complete retrieval path and documents CPU cost. [Interview questions](INTERVIEW_QUESTIONS.md)
