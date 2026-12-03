# Evaluation data

`queries.json` and `results.md` belong to one fixed collection. The labels in `queries.json` name passages by `chunk_id`, so they only hold for these exact passages.

## Collection

- 34 episodes, one per built-in RSS feed, downloaded on 2026-12-02. `dataset.json` lists each episode with its audio URL, duration and passage count.
- About 42 hours of audio and 4,645 passages.
- Transcribed with Parakeet TDT 0.6B v3 (fp16 weights). Segments are cut at sentence ends, pauses over 0.8 s, or 32 words, and keep word timings.
- Chunked with the defaults: 120 words, one overlapping segment.
- Embeddings: `Qwen/Qwen3-Embedding-0.6B`. BM25: `k1 = 1.5`, `b = 0.75`.

## Labels

15 queries: q01–q05 use words spoken in the episodes, q06–q10 paraphrase them, q11–q15 are vague descriptions. Candidates are the top 10 of each method, pooled. Grade 2 answers the query, grade 1 is partly relevant, unlisted passages count as not relevant.

## Reproducing the results

Use the same `data/` folder (transcripts, chunks and indexes), shared outside Git. Then:

```powershell
python evaluate_search.py
```

Downloading the feeds again gives different episodes once new ones are published. Transcribing again with another build of the model (for example the INT8 CPU model) changes some words and passage boundaries. Either way the labels stop matching, and the queries need new labels.
