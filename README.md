# Extracting Information from Legal Documents Using RAG

A Retrieval-Augmented Generation (RAG) system built over 644 legal documents — NDAs, annotated commercial contracts, and M&A agreements — that answers natural-language questions by retrieving the relevant clause and generating a grounded answer. Evaluated end-to-end against a 6,695-question benchmark to measure exactly where retrieval succeeds and where it breaks down.

**Tools used:** LangChain, Chroma (vector database), Hugging Face embeddings (`BAAI/bge-small-en-v1.5`), Groq-hosted LLM (`openai/gpt-oss-20b`), Ragas, pandas, scikit-learn

## Key Insights

**Document length varies by three orders of magnitude depending on contract type.** NDAs average ~1.6k words, annotated commercial contracts (CUAD) average ~7.8k words, and merger agreements (MAUD) average ~53.7k words — with some running past 150,000 words. This single fact drives most downstream design decisions, from chunk size to why merger agreements dominate the chunk count.

![Document length by type](doc_length_by_type.png)

**The corpus vocabulary is dominated by legal boilerplate**, not content-specific terms — *company, shall, agreement, section, parent, party* top the frequency list. This confirms these are genuine legal documents with consistent drafting conventions, and it's also why naive keyword search would struggle: the most common words carry the least distinguishing information.

![20 most frequent words](top_frequent_words.png)

**Only three near-duplicate document pairs exist out of 644**, found via TF-IDF cosine similarity — two were exact copies (a CBP/DHS NDA template reused verbatim, and a duplicated consulting agreement) and one was a 0.989-similarity pair likely filed by two related companies. All duplicates were kept rather than removed, since the benchmark could point to either copy.

![Cosine similarity across 10 random documents](similarity_random10.png)

**A 1000-character chunk size with 200-character overlap was chosen deliberately**, not by default: the benchmark's gold answers average 727 characters, so a single chunk can usually contain a complete answer, while still fitting comfortably within the embedding model's input window and letting 5 retrieved chunks fit in the LLM's prompt. After filtering out very short chunks (headers, page numbers, stray punctuation), the corpus produced 94,317 chunks for embedding.

![Chunk length distribution after filtering](chunk_length_filtered.png)

**Retrieval found the right document far more often than it found the right clause.** Across 500 sampled benchmark questions, file-level Hit Rate@5 was 60.0%, but span-level Hit Rate@5 (did the retrieved chunk actually overlap the gold answer text) was only 13.6%. Performance also varied sharply by document type: CUAD questions hit the right file 80.9% of the time, versus just 28.7% for ContractNLI and 31.7% for MAUD — the longer, more complex merger agreements are structurally harder to retrieve from precisely.

**On a 10-question Ragas evaluation sample, the model refused to answer 70% of the time** — a deliberately conservative design choice (the prompt instructs it to say "I cannot find this in the provided documents" rather than guess), which avoids hallucination at the cost of recall. Where the gold clause was retrieved, the generated answers were accurate and well-grounded, quoting the correct contract language.

## What's Covered

1. Data loading and preprocessing — manual file reading with encoding fallback (utf-8, utf-8-sig, latin-1), text cleaning, metadata tracking
2. Exploratory analysis — document length distributions, word frequency, and TF-IDF-based duplicate/similarity detection
3. Chunking strategy — recursive character splitting tuned to the benchmark's gold-answer length
4. Vector embedding and storage — local Hugging Face embeddings into a persisted Chroma vector database
5. RAG chain construction — retriever + prompt template + LLM, returning both the answer and its source documents
6. Evaluation — retrieval metrics (Hit Rate@k, MRR@10) at both file and span level, plus Ragas-based generation quality scoring
7. Manual review of generated answers, refusal-rate analysis, and recommendations for improving retrieval precision

## Data Source

644 legal documents across four categories — ContractNLI (93 NDAs), CUAD (431 annotated commercial contracts), MAUD (117 M&A agreements), and a small Privacy QA set (3 documents) — with benchmark question-answer pairs (6,695 total) specifying a gold source file and gold answer span per question.

## Notebook

See [`RAG_Legal_Docs_Cleaned.ipynb`](RAG_Legal_Docs.ipynb) for the full pipeline and analysis.
