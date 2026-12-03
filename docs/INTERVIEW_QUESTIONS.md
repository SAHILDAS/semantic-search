# Interview questions

## NLP and embeddings

1. How does tokenization differ for BM25 and MiniLM?
2. When can removing a stop word alter a query's intent?
3. What is the difference between stemming and lemmatization?
4. What information does bag-of-words retain?
5. Why are vocabulary vectors sparse?
6. How do Word2Vec and GloVe use context differently?
7. What distinguishes static and contextual embeddings?
8. How does a bi-encoder represent a query and a passage?
9. What training signal does contrastive learning use?
10. Why can a paraphrase and a contradiction both have high similarity?
11. Why should you record an embedding model revision?
12. How do word-piece limits affect chunking?

## Vector mathematics and indexing

13. What is the difference between a scalar, a vector, and a matrix?
14. How do you calculate L1 and L2 norms?
15. What does the vector dot product measure?
16. How does cosine account for vector magnitude?
17. What does a zero dot product mean for two nonzero vectors?
18. Why is cosine undefined for a zero vector?
19. When do cosine and inner product rankings agree?
20. When could Manhattan and Euclidean distances order candidates differently?
21. What do you verify before comparing two vectors?
22. What does a two-dimensional PCA projection preserve?
23. What is the computational cost of exact vector search?
24. How does HNSW find a neighbor?
25. What are the roles of IVF and product quantization?
26. How would you evaluate approximate index recall?
27. Why do vector indexes need stable document or chunk identifiers?
28. How can stale caches reintroduce deleted items?

## Lexical, hybrid, and RAG

29. How does an inverted index map terms to passages?
30. How does inverse document frequency weight rare terms?
31. Why does TF-IDF often use L2 normalization?
32. How do BM25's k1 and b affect ranking?
33. How does BM25 handle repeated terms?
34. Which retrieval method would you test first for an exact error code?
35. Why do raw BM25 and cosine scores have different meanings?
36. How does Reciprocal Rank Fusion handle candidates missing from a list?
37. How does changing candidate depth affect hybrid search?
38. Why does a cross-encoder usually add more latency than a bi-encoder?
39. What makes a result rerankable in a two-stage system?
40. How does a retrieval failure affect a downstream RAG answer?

## Evaluation and operations

41. How does Precision@K handle fewer than K results?
42. How does Recall@K handle queries without relevant judgments?
43. How does MRR differ from MAP?
44. What is graded relevance and where does nDCG use it?
45. How do duplicated passages affect document-level metrics?
46. What does Hit Rate@K reveal about query coverage?
47. How would you design a fair lexical-versus-dense benchmark?
48. Why should cold and warm latency be measured separately?
49. How does metadata filtering interact with vector search and candidate recall?
50. Why do ingestion and version updates belong in the same transaction?
51. What steps prevent an upload from consuming unbounded CPU and storage?
52. What evidence would justify moving from exact to approximate retrieval?
