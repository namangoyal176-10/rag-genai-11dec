# RAG Assignment · Image-to-Text Pipeline

An 8-step Retrieval-Augmented Generation (RAG) pipeline over scanned PDF documents whose text lives inside images (no text layer).

## Pipeline Architecture

### Indexing (Build Once)
1. **Load & Extract (Image -> Text)**: Opens `hostel_handbook_scanned.pdf` via PyMuPDF, renders pages at 300 DPI, and extracts text with Tesseract OCR while preserving page numbers.
2. **Clean**: Performs whitespace removal, repeated header/footer removal, page number removal, duplicate line removal, and Unicode text normalization.
3. **Chunk (Semantic)**: Splits text into sentences (never across pages) and groups them using `all-MiniLM-L6-v2` cosine similarity (`similarity_threshold=0.3`, `min_chars=120`, `max_chars=700`).
4. **Embed**: Encodes chunks into 384-dimensional normalized vectors using `sentence-transformers/all-MiniLM-L6-v2`.
5. **Vector Store**: Stores embeddings and page metadata in ChromaDB (`hostel_handbook`, cosine distance).

### Query Time & Evaluation
6. **Retrieve (Hybrid Search)**: Combines BM25 keyword search + ChromaDB dense search via Reciprocal Rank Fusion (RRF, `K=3`).
7. **Answer & Refusal**: Returns the best-matching passage with `[page X]` citation, or refuses (`I couldn't find this in the document.`) when the top similarity score is below `0.30`.
8. **Evaluation (K = 3)**: Compares Naive RAG (dense-only) vs. Required (Hybrid) on `golden_test_set.csv` across Hit@3, MRR, Answer Correctness, Faithfulness, and Refusal Rate, saving per-question metrics to `results.csv`.

## Files
- `create_pdf.py` — Generates `hostel_handbook_scanned.pdf` (3-page image-only PDF)
- `rag_pipeline.py` — Full 8-step RAG pipeline + evaluation
- `golden_test_set.csv` — 6 in-scope + 2 out-of-scope test questions
- `results.csv` — Per-question evaluation results
- `terminal_output.txt` — Full terminal output from Steps 0–8
- `terminal_output.png` — Terminal screenshot of the run output

## Usage

```bash
pip install -r requirements.txt
python3 create_pdf.py
python3 rag_pipeline.py
```

Optional custom question for live demo:
```bash
python3 rag_pipeline.py --question "What are the quiet hours?"
```
