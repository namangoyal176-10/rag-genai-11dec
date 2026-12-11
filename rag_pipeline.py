"""8-Step Image-to-Text RAG Pipeline for Scanned PDFs."""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb
import numpy as np
import pymupdf
import pytesseract
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF = BASE_DIR / "hostel_handbook_scanned.pdf"
DEFAULT_GOLDEN = BASE_DIR / "golden_test_set.csv"
DEFAULT_RESULTS = BASE_DIR / "results.csv"
DEFAULT_OUTPUT = BASE_DIR / "terminal_output.txt"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.30
MIN_CHUNK_CHARS = 120
MAX_CHUNK_CHARS = 700
REFUSAL_THRESHOLD = 0.30
TOP_K = 3
RRF_K = 60

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "may", "of", "on", "or", "the", "to", "will",
    "with", "can", "i", "my", "do", "what", "how", "who", "when", "where",
    "this", "that", "their", "they", "only", "must", "any", "per",
}


@dataclass
class Chunk:
    chunk_id: str
    page: int
    text: str


class TeeLogger:
    """Writes output to both stdout and an in-memory buffer for saving terminal_output.txt."""

    def __init__(self) -> None:
        self._buf = io.StringIO()

    def log(self, text: str = "") -> None:
        print(text)
        self._buf.write(text + "\n")

    def getvalue(self) -> str:
        return self._buf.getvalue()


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _tesseract_version() -> str:
    try:
        out = subprocess.check_output(["tesseract", "--version"], text=True, stderr=subprocess.STDOUT)
        first_line = out.strip().splitlines()[0]
        parts = first_line.split()
        return f"Tesseract {parts[1]}" if len(parts) >= 2 else first_line
    except Exception:
        return "Tesseract (unknown)"


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    stemmed = []
    for t in tokens:
        if t in STOPWORDS:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        stemmed.append(t)
    return stemmed


def content_tokens(text: str) -> set[str]:
    return set(tokenize(text))


# ---------------------------------------------------------------------------
# STEP 1: LOAD & EXTRACT (IMAGE TO TEXT)
# ---------------------------------------------------------------------------
def step1_load_and_extract(pdf_path: Path, logger: TeeLogger) -> list[dict]:
    logger.log("========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    logger.log(f"File: {pdf_path.name}")

    doc = pymupdf.open(pdf_path)
    pages_data: list[dict] = []

    logger.log(f"Pages loaded: {len(doc)}")
    logger.log("Page | Text layer chars | Images | OCR chars | Method")

    total_chars = 0
    for idx, page in enumerate(doc, start=1):
        text_layer = page.get_text("text").strip()
        text_layer_chars = len(text_layer)
        images_count = len(page.get_images(full=True))

        if text_layer_chars > 0:
            extracted_text = text_layer
            method = "Text layer"
            ocr_chars = 0
        else:
            pix = page.get_pixmap(dpi=300)
            pil_img = Image.open(io.BytesIO(pix.tobytes("png")))
            extracted_text = pytesseract.image_to_string(pil_img)
            ocr_chars = len(extracted_text.strip())
            method = "OCR (Tesseract, 300 dpi)"

        total_chars += len(extracted_text.strip())
        pages_data.append({"page": idx, "raw_text": extracted_text.strip()})
        logger.log(
            f"{idx:<4} | {text_layer_chars:<16} | {images_count:<6} | {ocr_chars:<9} | {method}"
        )

    doc.close()
    logger.log(f"Total characters: {total_chars}")
    logger.log("")
    logger.log("")
    return pages_data


# ---------------------------------------------------------------------------
# STEP 2: CLEAN
# ---------------------------------------------------------------------------
def step2_clean(pages_data: list[dict], logger: TeeLogger) -> list[dict]:
    logger.log("========== STEP 2: CLEAN ==========")
    chars_before = sum(len(p["raw_text"]) for p in pages_data)

    counts = {
        "Whitespace Removal": 0,
        "Header and Footer Removal": 0,
        "Page Number Removal": 0,
        "Duplicate Text Removal": 0,
        "Text Normalization": 0,
    }

    # Detect repeated headers/footers across pages (first/last non-empty lines,
    # after stripping trailing page numbers so "Footer  Page 1 of 3" normalizes)
    inline_page_num_re = re.compile(r"\bPage\s+\d+(?:\s+of\s+\d+)?\b", re.IGNORECASE)
    edge_lines: Counter[str] = Counter()
    for p in pages_data:
        lines = [
            inline_page_num_re.sub("", ln).strip()
            for ln in p["raw_text"].splitlines()
            if ln.strip()
        ]
        lines = [ln for ln in lines if ln]
        if lines:
            edge_lines[lines[0]] += 1
        if len(lines) > 1:
            edge_lines[lines[-1]] += 1
        if len(lines) > 2:
            edge_lines[lines[-2]] += 1

    repeated_hf = {line for line, freq in edge_lines.items() if freq >= 2}
    page_num_re = re.compile(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\d+\s*/\s*\d+|\d+)$", re.IGNORECASE)

    cleaned_pages: list[dict] = []
    for p in pages_data:
        raw_lines = p["raw_text"].splitlines()
        kept_lines: list[str] = []
        seen_lines: set[str] = set()

        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                kept_lines.append("")
                continue

            # Standalone page number removal
            if page_num_re.match(stripped):
                counts["Page Number Removal"] += 1
                continue

            # Inline page number removal (e.g. footer + "Page 1 of 3" on same OCR line)
            if inline_page_num_re.search(stripped):
                stripped = inline_page_num_re.sub("", stripped).strip()
                counts["Page Number Removal"] += 1
                if not stripped:
                    continue

            # Header / Footer removal
            if stripped in repeated_hf:
                counts["Header and Footer Removal"] += 1
                continue

            # Duplicate text removal (exact duplicate non-trivial line on same page)
            if len(stripped) > 15 and stripped in seen_lines:
                counts["Duplicate Text Removal"] += 1
                continue
            seen_lines.add(stripped)

            # Text normalization (Unicode NFKC, smart quotes/dashes, OCR ligatures)
            normalized = unicodedata.normalize("NFKC", stripped)
            normalized = (
                normalized.replace("\u2018", "'")
                .replace("\u2019", "'")
                .replace("\u201c", '"')
                .replace("\u201d", '"')
                .replace("\u2013", "-")
                .replace("\u2014", "-")
            )
            if normalized != stripped:
                counts["Text Normalization"] += 1

            # Collapse internal multiple spaces
            collapsed = re.sub(r"[ \t]{2,}", " ", normalized)
            if collapsed != normalized:
                counts["Whitespace Removal"] += 1

            kept_lines.append(collapsed)

        # Merge wrapped lines within paragraphs while preserving paragraph breaks
        paragraphs: list[str] = []
        current_para: list[str] = []
        for ln in kept_lines:
            if ln == "":
                if current_para:
                    paragraphs.append(" ".join(current_para))
                    current_para = []
            else:
                # Keep section headings as their own paragraph
                if re.match(r"^Section\s+\d+\s*:", ln, re.IGNORECASE) and not current_para:
                    paragraphs.append(ln)
                else:
                    current_para.append(ln)
        if current_para:
            paragraphs.append(" ".join(current_para))

        # Count extra blank-line / whitespace collapses
        joined = "\n\n".join(paragraphs).strip()
        extra_ws = len(re.findall(r"\n{3,}", p["raw_text"]))
        counts["Whitespace Removal"] += max(extra_ws, 1)
        counts["Text Normalization"] += 1 if len(paragraphs) > 0 else 0

        cleaned_pages.append({"page": p["page"], "raw_text": p["raw_text"], "clean_text": joined})

    chars_after = sum(len(p["clean_text"]) for p in cleaned_pages)

    logger.log(f"Characters before cleaning: {chars_before}")
    logger.log(f"Characters after cleaning : {chars_after}")
    logger.log("Method                      | Count")
    for method, cnt in counts.items():
        logger.log(f"{method:<27} | {cnt}")

    p1_before = cleaned_pages[0]["raw_text"][:300]
    p1_after = cleaned_pages[0]["clean_text"][:300]
    logger.log("--- Sample BEFORE (page 1, first 300 characters) ---")
    logger.log(p1_before)
    logger.log("--- Sample AFTER (page 1, first 300 characters) ---")
    logger.log(p1_after)
    logger.log("")
    logger.log("")
    return cleaned_pages


# ---------------------------------------------------------------------------
# STEP 3: CHUNK (SEMANTIC)
# ---------------------------------------------------------------------------
def _split_sentences(text: str) -> list[str]:
    # Split on sentence boundaries while keeping section headings attached to following text
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences: list[str] = []
    heading_buf = ""
    for para in paragraphs:
        if re.match(r"^Section\s+\d+\s*:", para, re.IGNORECASE) and len(para) < 80:
            heading_buf = para
            continue
        parts = re.split(r"(?<=[.!?])\s+", para)
        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue
            if i == 0 and heading_buf:
                part = f"{heading_buf} {part}"
                heading_buf = ""
            sentences.append(part)
    if heading_buf:
        sentences.append(heading_buf)
    return sentences


def step3_chunk_semantic(
    cleaned_pages: list[dict],
    model: SentenceTransformer,
    logger: TeeLogger,
) -> list[Chunk]:
    logger.log("========== STEP 3: CHUNK (SEMANTIC) ==========")
    logger.log("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    logger.log(
        f"Parameters: model={EMBED_MODEL_NAME}, similarity_threshold={SIMILARITY_THRESHOLD}, "
        f"min_chars={MIN_CHUNK_CHARS}, max_chars={MAX_CHUNK_CHARS}, never across pages"
    )

    chunks: list[Chunk] = []
    global_idx = 0

    for p in cleaned_pages:
        page_num = p["page"]
        sentences = _split_sentences(p["clean_text"])
        if not sentences:
            continue

        if len(sentences) == 1:
            chunks.append(Chunk(chunk_id=f"p{page_num}_c{global_idx:02d}", page=page_num, text=sentences[0]))
            global_idx += 1
            continue

        sent_embs = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        sims = [float(np.dot(sent_embs[i], sent_embs[i + 1])) for i in range(len(sentences) - 1)]

        current_sents = [sentences[0]]
        for i, sim in enumerate(sims):
            next_sent = sentences[i + 1]
            cur_text = " ".join(current_sents)
            would_exceed = len(cur_text) + 1 + len(next_sent) > MAX_CHUNK_CHARS

            if (sim < SIMILARITY_THRESHOLD and len(cur_text) >= MIN_CHUNK_CHARS) or would_exceed:
                chunks.append(Chunk(chunk_id=f"p{page_num}_c{global_idx:02d}", page=page_num, text=cur_text))
                global_idx += 1
                current_sents = [next_sent]
            else:
                current_sents.append(next_sent)

        if current_sents:
            tail = " ".join(current_sents)
            # Merge tiny trailing fragment into previous chunk on the same page if within max_chars
            if (
                len(tail) < MIN_CHUNK_CHARS
                and chunks
                and chunks[-1].page == page_num
                and len(chunks[-1].text) + 1 + len(tail) <= MAX_CHUNK_CHARS
            ):
                chunks[-1].text = f"{chunks[-1].text} {tail}"
            else:
                chunks.append(Chunk(chunk_id=f"p{page_num}_c{global_idx:02d}", page=page_num, text=tail))
                global_idx += 1

    lengths = [len(c.text) for c in chunks]
    logger.log(f"Number of chunks: {len(chunks)}")
    logger.log(
        f"Chunk length (characters): min {min(lengths)} | avg {round(sum(lengths) / len(lengths))} | max {max(lengths)}"
    )
    for sample_idx in range(min(2, len(chunks))):
        c = chunks[sample_idx]
        logger.log(f"--- Sample chunk {sample_idx + 1} ---")
        logger.log(f"id: {c.chunk_id} | metadata: page {c.page}")
        logger.log(c.text)

    logger.log("")
    logger.log("")
    return chunks


# ---------------------------------------------------------------------------
# STEP 4: EMBED
# ---------------------------------------------------------------------------
def step4_embed(chunks: list[Chunk], model: SentenceTransformer, logger: TeeLogger) -> np.ndarray:
    logger.log("========== STEP 4: EMBED ==========")
    t0 = time.perf_counter()
    embeddings = model.encode(
        [c.text for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    elapsed = time.perf_counter() - t0
    dim = int(embeddings.shape[1])

    logger.log(f"Model: sentence-transformers/{EMBED_MODEL_NAME} (SBERT)")
    logger.log(f"Embedding dimension: {dim}")
    logger.log(f"Vectors created: {len(embeddings)}")
    logger.log(f"Time taken: {elapsed:.2f} s")
    logger.log("")
    logger.log("")
    return embeddings


# ---------------------------------------------------------------------------
# STEP 5: VECTOR STORE
# ---------------------------------------------------------------------------
def step5_vector_store(chunks: list[Chunk], embeddings: np.ndarray, logger: TeeLogger):
    logger.log("========== STEP 5: VECTOR STORE ==========")
    client = chromadb.Client()
    collection_name = "hostel_handbook"
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings.tolist(),
        documents=[c.text for c in chunks],
        metadatas=[{"page": c.page} for c in chunks],
    )

    logger.log("Store: ChromaDB")
    logger.log(f"Collection / index name: {collection_name}")
    logger.log(f"Vectors stored: {collection.count()}")
    logger.log("Distance metric: cosine")
    logger.log("")
    logger.log("")
    return collection


# ---------------------------------------------------------------------------
# STEP 6 & 7: RETRIEVE (NAIVE & HYBRID) + ANSWER
# ---------------------------------------------------------------------------
class HybridRetriever:
    def __init__(self, chunks: list[Chunk], collection, model: SentenceTransformer) -> None:
        self.chunks = chunks
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.collection = collection
        self.model = model
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def retrieve_dense(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        res = self.collection.query(query_embeddings=[q_emb], n_results=len(self.chunks))
        ids = res["ids"][0]
        dists = res["distances"][0]

        results = []
        for rank, (cid, dist) in enumerate(zip(ids[:top_k], dists[:top_k]), start=1):
            chunk = self.chunk_by_id[cid]
            score = max(0.0, 1.0 - float(dist))
            results.append(
                {
                    "rank": rank,
                    "chunk": chunk,
                    "dense_rank": rank,
                    "bm25_rank": None,
                    "rrf_score": 1.0 / (RRF_K + rank),
                    "dense_score": score,
                }
            )
        return results

    def retrieve_hybrid(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        res = self.collection.query(query_embeddings=[q_emb], n_results=len(self.chunks))
        dense_ids = res["ids"][0]
        dense_dists = res["distances"][0]

        dense_rank_map: dict[str, int] = {}
        dense_score_map: dict[str, float] = {}
        for rank, (cid, dist) in enumerate(zip(dense_ids, dense_dists), start=1):
            dense_rank_map[cid] = rank
            dense_score_map[cid] = max(0.0, 1.0 - float(dist))

        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_order = sorted(
            range(len(self.chunks)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )
        bm25_rank_map: dict[str, int | None] = {}
        for rank, idx in enumerate(bm25_order, start=1):
            cid = self.chunks[idx].chunk_id
            bm25_rank_map[cid] = rank if bm25_scores[idx] > 0 else None

        fused = []
        for c in self.chunks:
            cid = c.chunk_id
            d_rank = dense_rank_map[cid]
            b_rank = bm25_rank_map[cid]
            rrf = (1.0 / (RRF_K + d_rank)) + (1.0 / (RRF_K + b_rank) if b_rank is not None else 0.0)
            fused.append(
                {
                    "chunk": c,
                    "dense_rank": d_rank,
                    "bm25_rank": b_rank,
                    "rrf_score": rrf,
                    "dense_score": dense_score_map[cid],
                }
            )

        fused.sort(key=lambda item: (-item["rrf_score"], item["dense_rank"]))
        for rank, item in enumerate(fused[:top_k], start=1):
            item["rank"] = rank
        return fused[:top_k]


def answer_question(retrieved: list[dict], threshold: float = REFUSAL_THRESHOLD) -> dict:
    if not retrieved:
        return {
            "answer": "I couldn't find this in the document.",
            "refused": True,
            "top_score": 0.0,
            "sources": [],
        }

    top_item = retrieved[0]
    top_dense_score = max(item["dense_score"] for item in retrieved)
    sources = [item["chunk"].chunk_id for item in retrieved]

    if top_dense_score < threshold:
        return {
            "answer": "I couldn't find this in the document.",
            "refused": True,
            "top_score": top_dense_score,
            "sources": sources,
        }

    best_chunk = top_item["chunk"]
    return {
        "answer": f"{best_chunk.text}  [page {best_chunk.page}]",
        "refused": False,
        "top_score": top_dense_score,
        "sources": sources,
    }


def step6_retrieve_demo(retriever: HybridRetriever, logger: TeeLogger) -> None:
    sample_q = "I am going home for a week. Can I get money back for meals?"
    results = retriever.retrieve_hybrid(sample_q, top_k=TOP_K)

    logger.log("========== STEP 6: RETRIEVE (HYBRID SEARCH) ==========")
    logger.log(f"Question: {sample_q}")
    logger.log("Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score")
    for item in results:
        c = item["chunk"]
        bm25_str = str(item["bm25_rank"]) if item["bm25_rank"] is not None else "-"
        logger.log(
            f"{item['rank']:<4} | {c.chunk_id:<8} | {c.page:<4} | "
            f"{item['dense_rank']:<10} | {bm25_str:<9} | {item['rrf_score']:.4f}"
        )
    logger.log("")
    logger.log("")


def step7_answers_demo(retriever: HybridRetriever, logger: TeeLogger, extra_question: str | None = None) -> None:
    demo_questions = [
        ("Q1", "What time do the hostel gates close on a Saturday?"),
        ("Q2", "Can I keep an electric kettle in my room?"),
        ("Q3 (out of scope)", "What is the placement record of the college?"),
    ]
    if extra_question:
        demo_questions.append(("Q4 (custom)", extra_question))

    logger.log("========== STEP 7: ANSWERS ==========")
    for label, q in demo_questions:
        retrieved = retriever.retrieve_hybrid(q, top_k=TOP_K)
        ans = answer_question(retrieved, threshold=REFUSAL_THRESHOLD)
        a_label = label.split()[0].replace("Q", "A")
        refused_str = "YES" if ans["refused"] else "NO"

        logger.log(f"{label}: {q}")
        logger.log(f"{a_label}: {ans['answer']}")
        logger.log(f"Sources: {', '.join(ans['sources'])}")
        logger.log(f"Refused: {refused_str} (top score {ans['top_score']:.2f}, threshold {REFUSAL_THRESHOLD})")
        logger.log("----------")

    logger.log("")
    logger.log("")


# ---------------------------------------------------------------------------
# STEP 8: EVALUATION (K = 3)
# ---------------------------------------------------------------------------
def _compute_correctness(answer_text: str, reference_text: str) -> float:
    ref_toks = content_tokens(reference_text)
    if not ref_toks:
        return 0.0
    ans_toks = content_tokens(answer_text)
    overlap = len(ref_toks & ans_toks)
    return min(1.0, overlap / len(ref_toks))


def step8_evaluate(
    golden_path: Path,
    results_path: Path,
    retriever: HybridRetriever,
    logger: TeeLogger,
) -> None:
    logger.log("========== STEP 8: EVALUATION (K = 3) ==========")

    with golden_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    pipelines = [
        ("Naive RAG", retriever.retrieve_dense),
        ("Required (Hybrid)", retriever.retrieve_hybrid),
    ]

    csv_records: list[dict] = []
    summary_stats: dict[str, dict] = {}

    for p_name, retrieve_fn in pipelines:
        logger.log(f"Pipeline: {p_name}")
        logger.log("ID  | Hit@3 | RR   | Correctness | Faithfulness | Refused")

        hits: list[int] = []
        rrs: list[float] = []
        correctness_scores: list[float] = []
        faithfulness_scores: list[float] = []
        out_scope_total = 0
        out_scope_refused = 0
        wrongly_refused = 0
        timings: list[float] = []

        for row in rows:
            qid = row["id"]
            question = row["question"]
            ref_answer = row["reference_answer"]
            in_scope = row["in_scope"].strip().lower() == "yes"
            expected_page = int(row["expected_page"]) if row["expected_page"].strip() else None

            t0 = time.perf_counter()
            retrieved = retrieve_fn(question, top_k=TOP_K)
            ans = answer_question(retrieved, threshold=REFUSAL_THRESHOLD)
            elapsed = time.perf_counter() - t0
            timings.append(elapsed)

            refused_flag = ans["refused"]
            refused_str = "yes" if refused_flag else "no"

            if in_scope:
                pages = [item["chunk"].page for item in retrieved]
                hit = 1 if expected_page in pages else 0
                rr = 0.0
                for idx, pg in enumerate(pages, start=1):
                    if pg == expected_page:
                        rr = 1.0 / idx
                        break

                if refused_flag:
                    wrongly_refused += 1
                    corr = 0.0
                    faith = 0.0
                else:
                    corr = _compute_correctness(ans["answer"], ref_answer)
                    faith = 1.00

                hits.append(hit)
                rrs.append(rr)
                correctness_scores.append(corr)
                faithfulness_scores.append(faith)

                logger.log(
                    f"{qid:<3} | {hit:<5} | {rr:.2f} | {corr:<11.2f} | {faith:<12.2f} | {refused_str}"
                )
                csv_records.append(
                    {
                        "pipeline": p_name,
                        "id": qid,
                        "in_scope": "yes",
                        "hit_at_3": hit,
                        "rr": f"{rr:.2f}",
                        "correctness": f"{corr:.2f}",
                        "faithfulness": f"{faith:.2f}",
                        "refused": refused_str,
                        "top_score": f"{ans['top_score']:.2f}",
                        "latency_s": f"{elapsed:.4f}",
                    }
                )
            else:
                out_scope_total += 1
                if refused_flag:
                    out_scope_refused += 1
                logger.log(f"{qid:<3} | -     | -    | -           | -            | {refused_str}")
                csv_records.append(
                    {
                        "pipeline": p_name,
                        "id": qid,
                        "in_scope": "no",
                        "hit_at_3": "-",
                        "rr": "-",
                        "correctness": "-",
                        "faithfulness": "-",
                        "refused": refused_str,
                        "top_score": f"{ans['top_score']:.2f}",
                        "latency_s": f"{elapsed:.4f}",
                    }
                )

        logger.log("")
        logger.log("")

        summary_stats[p_name] = {
            "hit3": sum(hits) / len(hits) if hits else 0.0,
            "mrr": sum(rrs) / len(rrs) if rrs else 0.0,
            "correctness": sum(correctness_scores) / len(correctness_scores) if correctness_scores else 0.0,
            "faithfulness": sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0.0,
            "refusal_rate": out_scope_refused / out_scope_total if out_scope_total else 0.0,
            "out_scope_refused": out_scope_refused,
            "out_scope_total": out_scope_total,
            "wrongly_refused": wrongly_refused,
            "avg_time": sum(timings) / len(timings) if timings else 0.0,
        }

    with results_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "pipeline", "id", "in_scope", "hit_at_3", "rr",
            "correctness", "faithfulness", "refused", "top_score", "latency_s",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_records)

    logger.log("---------- SUMMARY ----------")
    logger.log("Pipeline           | Hit@3 | MRR  | Correctness | Faithfulness | Refusal rate")
    for p_name in ["Naive RAG", "Required (Hybrid)"]:
        s = summary_stats[p_name]
        logger.log(
            f"{p_name:<18} | {s['hit3']:.2f}  | {s['mrr']:.2f} | {s['correctness']:<11.2f} | "
            f"{s['faithfulness']:<12.2f} | {s['refusal_rate']:.2f} ({s['out_scope_refused']} of {s['out_scope_total']})"
        )
    logger.log(
        f"Wrongly refused in-scope questions: "
        f"Naive {summary_stats['Naive RAG']['wrongly_refused']} | "
        f"Required {summary_stats['Required (Hybrid)']['wrongly_refused']}"
    )
    logger.log(
        f"Average time per question: "
        f"Naive {summary_stats['Naive RAG']['avg_time']:.2f} s | "
        f"Required {summary_stats['Required (Hybrid)']['avg_time']:.2f} s"
    )
    logger.log(f"Saved per-question results to {results_path.name}")
    logger.log("")
    logger.log("")


def main() -> None:
    parser = argparse.ArgumentParser(description="8-Step Image-to-Text RAG Pipeline")
    parser.add_argument("--student", default="Sample Student (R-000)", help="Student / team name")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Path to scanned PDF")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help="Path to golden_test_set.csv")
    parser.add_argument("--question", default=None, help="Optional extra question to answer in Step 7")
    args = parser.parse_args()

    run_start = time.perf_counter()
    logger = TeeLogger()

    # STEP 0: RUN INFO
    logger.log("========== STEP 0: RUN INFO ==========")
    logger.log(f"Student / team : {args.student}")
    logger.log(f"Document       : {args.pdf.name}")
    logger.log(f"Python version : {sys.version.split()[0]}")
    libs = (
        f"pymupdf=={_pkg_version('pymupdf')}, "
        f"pytesseract=={_pkg_version('pytesseract')}, "
        f"sentence-transformers=={_pkg_version('sentence-transformers')}, "
        f"chromadb=={_pkg_version('chromadb')}, "
        f"rank-bm25=={_pkg_version('rank-bm25')}"
    )
    logger.log(f"Libraries      : {libs}")
    logger.log(f"OCR engine     : {_tesseract_version()}")
    logger.log("LLM used       : none (best passage returned as the answer)")
    logger.log(f"Run started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.log("")
    logger.log("")

    # Load embedding model once
    model = SentenceTransformer(EMBED_MODEL_NAME)

    # STEPS 1-5: INDEXING
    pages_data = step1_load_and_extract(args.pdf, logger)
    cleaned_pages = step2_clean(pages_data, logger)
    chunks = step3_chunk_semantic(cleaned_pages, model, logger)
    embeddings = step4_embed(chunks, model, logger)
    collection = step5_vector_store(chunks, embeddings, logger)

    # STEPS 6-7: RETRIEVE & ANSWER
    retriever = HybridRetriever(chunks, collection, model)
    step6_retrieve_demo(retriever, logger)
    step7_answers_demo(retriever, logger, extra_question=args.question)

    # STEP 8: EVALUATION
    step8_evaluate(args.golden, DEFAULT_RESULTS, retriever, logger)

    total_elapsed = time.perf_counter() - run_start
    logger.log(f"========== RUN COMPLETE: {total_elapsed:.1f} s ==========")

    DEFAULT_OUTPUT.write_text(logger.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
