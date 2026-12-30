# ResearchBrain

Local research discovery with traceable evidence. Component two of Nexus AI.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install .
researchbrain --demo --query "treatment uptake" --topic "long term safety" --out report.json
researchbrain paper.pdf notes.md --query "primary endpoint" --topic "follow-up duration" --out report.json
python -m unittest discover -s tests -v
```

The example is synthetic; it is not medical or scientific evidence.

## What it does

- Ingest text-based PDF, TXT and Markdown. No OCR. SHA-256 document IDs and page-relative character offsets in extracted text; duplicate bytes are deduplicated.
- Rank overlapping chunks using TF-IDF and optional deterministic truncated-SVD latent retrieval. Lexical overlap is required; scores are not probabilities. This is lightweight local retrieval, not a neural embedding model.
- Extractive retrieval-augmented answer with verbatim citations and abstention when no relevant terms are found.
- Opt-in local Ollama generation via `--local-model YOUR_INSTALLED_MODEL`: retrieved excerpts and query go to the loopback model; only use authorized text. The adapter verifies exact quote substrings and citation IDs, not semantic entailment; invalid answers fall back to extractive output. Tests use mock responses, not a live installed model.
- Produce a co-occurrence graph with traceable chunk IDs, explicit direction-conflict candidates across distinct documents, and topic coverage counts.
- Never describe candidate conflicts or missing terms as scientifically established contradictions or gaps. Differences in populations, methods, time and confounders require human review.

```mermaid
flowchart LR
 A[Documents] --> B[Pages, SHA-256, chunks]
 B --> C[TF-IDF and latent retrieval]
 C --> D[Extractive answer]
 C --> E[Optional local model]
 E --> F[Quote validation]
 B --> G[Co-occurrence graph]
 B --> H[Conflict candidates and coverage]
 D --> I[JSON report]
 F --> I
 G --> I
 H --> I
```

## Limitations and security

Local trusted-user tool, not a multi-user server. File cap 8 MiB, PDF up to 200 pages, 1 million extracted characters per document, 2 million per corpus, 50 documents and 2,000 chunks. PDF decoding is not sandboxed; do not ingest malicious or untrusted PDFs. No external searches, downloads, uploaded private corpora, medical decisions, or model performance claims. The optional generator runs only if explicitly requested. Default reports include source quotations: keep sensitive outputs local and never commit them. No cloud API keys required.

The directional conflict heuristic only recognizes simple subject/verb/object statements (increase/decrease and explicit negation), and topic coverage counts documents with all query terms in a chunk. Neither substitutes for a systematic review.
