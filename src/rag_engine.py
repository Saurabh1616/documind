"""
RAG Engine for DocuMind.
Handles chunking, hybrid vector search (TF-IDF + BM25/keyword scoring),
exact page citation tracking, and offline local answer extraction.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.document_parser import ParsedDocument


@dataclass
class TextChunk:
    chunk_id: int
    text: str
    page_number: int
    document_name: str
    word_count: int
    char_start: int = 0
    char_end: int = 0


@dataclass
class SearchResult:
    chunk: TextChunk
    score: float
    matched_terms: List[str]

    @property
    def citation(self) -> str:
        return f"{self.chunk.document_name} (Page {self.chunk.page_number})"


class RAGEngine:
    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 120):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks: List[TextChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.is_indexed = False

    def chunk_document(self, doc: ParsedDocument) -> List[TextChunk]:
        """Split document pages into overlapping text chunks with page tracking."""
        doc_chunks: List[TextChunk] = []
        chunk_counter = len(self.chunks)

        for page in doc.pages:
            text = page.text.strip()
            if not text:
                continue

            # If page text is shorter than chunk_size, keep as single chunk
            if len(text) <= self.chunk_size:
                chunk_counter += 1
                doc_chunks.append(TextChunk(
                    chunk_id=chunk_counter,
                    text=text,
                    page_number=page.page_number,
                    document_name=doc.filename,
                    word_count=len(text.split()),
                    char_start=0,
                    char_end=len(text)
                ))
                continue

            # Sliding window split
            start = 0
            text_len = len(text)
            while start < text_len:
                end = min(start + self.chunk_size, text_len)
                # Try not to cut in middle of sentence or word
                if end < text_len:
                    last_period = text.rfind(". ", start, end)
                    last_space = text.rfind(" ", start, end)
                    if last_period != -1 and last_period > start + (self.chunk_size // 2):
                        end = last_period + 1
                    elif last_space != -1 and last_space > start + (self.chunk_size // 2):
                        end = last_space

                chunk_str = text[start:end].strip()
                if chunk_str:
                    chunk_counter += 1
                    doc_chunks.append(TextChunk(
                        chunk_id=chunk_counter,
                        text=chunk_str,
                        page_number=page.page_number,
                        document_name=doc.filename,
                        word_count=len(chunk_str.split()),
                        char_start=start,
                        char_end=end
                    ))

                if end >= text_len:
                    break
                start = max(end - self.chunk_overlap, start + 1)

        return doc_chunks

    def index_documents(self, documents: List[ParsedDocument]):
        """Index multiple documents into the searchable vector space."""
        all_chunks: List[TextChunk] = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)

        self.chunks = all_chunks

        if not self.chunks:
            self.is_indexed = False
            return

        corpus = [c.text for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            max_features=15000
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        self.is_indexed = True

    def _keyword_overlap_score(self, query_tokens: List[str], text: str) -> float:
        """Calculate normalized BM25-style keyword overlap score."""
        if not query_tokens:
            return 0.0
        text_lower = text.lower()
        score = 0.0
        for token in query_tokens:
            if len(token) > 2 and token in text_lower:
                # Count occurrences with diminishing returns
                count = text_lower.count(token)
                score += math.log(1 + count) * (1.5 if len(token) > 5 else 1.0)
        return score

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Perform hybrid retrieval combining vector similarity and keyword scoring."""
        if not self.is_indexed or not self.chunks or self.vectorizer is None:
            return []

        query = query.strip()
        if not query:
            return []

        # Vector cosine similarity
        query_vec = self.vectorizer.transform([query])
        cos_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # Keyword tokens
        tokens = re.findall(r"\b[a-zA-Z0-9_\-]{3,}\b", query.lower())

        results: List[SearchResult] = []
        for idx, chunk in enumerate(self.chunks):
            cos_sim = float(cos_scores[idx])
            kw_score = self._keyword_overlap_score(tokens, chunk.text)
            # Hybrid combined score
            combined_score = (cos_sim * 0.7) + (min(kw_score / 10.0, 1.0) * 0.3)

            matched = [t for t in tokens if t in chunk.text.lower()]

            if combined_score > 0.02 or matched:
                results.append(SearchResult(
                    chunk=chunk,
                    score=combined_score,
                    matched_terms=matched
                ))

        # Sort descending by score
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def build_context(self, search_results: List[SearchResult], max_chars: int = 4000) -> Tuple[str, List[Dict[str, Any]]]:
        """Format retrieved search results into a clean LLM context block with citations."""
        context_parts = []
        citations = []
        total_chars = 0

        for r in search_results:
            part = (
                f"[Source: {r.chunk.document_name} | Page: {r.chunk.page_number}]\n"
                f"{r.chunk.text}\n"
            )
            if total_chars + len(part) > max_chars and context_parts:
                break
            context_parts.append(part)
            total_chars += len(part)
            citations.append({
                "document": r.chunk.document_name,
                "page": r.chunk.page_number,
                "excerpt": r.chunk.text[:200] + ("..." if len(r.chunk.text) > 200 else ""),
                "score": round(r.score, 3)
            })

        return "\n---\n".join(context_parts), citations

    def offline_extractive_answer(self, query: str, search_results: List[SearchResult]) -> Dict[str, Any]:
        """Generate a coherent extractive answer when running in local offline zero-API mode."""
        if not search_results:
            return {
                "answer": "I could not find information addressing this query in the uploaded documents. Please try rephrasing or searching with specific keywords.",
                "citations": []
            }

        query_words = set(re.findall(r"\b\w{3,}\b", query.lower()))
        best_sentences = []

        for r in search_results[:3]:
            # Split chunk into sentences
            sentences = re.split(r"(?<=[.!?])\s+", r.chunk.text)
            for s in sentences:
                s_clean = s.strip()
                if len(s_clean) < 25:
                    continue
                s_words = set(re.findall(r"\b\w{3,}\b", s_clean.lower()))
                overlap = len(query_words.intersection(s_words))
                if overlap > 0:
                    best_sentences.append((overlap, r.chunk.page_number, r.chunk.document_name, s_clean))

        best_sentences.sort(key=lambda x: x[0], reverse=True)

        if not best_sentences:
            top_chunk = search_results[0].chunk
            summary = top_chunk.text[:300] + "..."
            answer_text = (
                f"**Most Relevant Document Passage (Page {top_chunk.page_number}):**\n\n"
                f"> {summary}\n\n"
                f"*(Note: Running in Local Offline Mode. Add a Gemini or OpenAI API key in the sidebar for full conversational reasoning.)*"
            )
        else:
            selected = best_sentences[:4]
            # Deduplicate
            seen = set()
            answer_parts = []
            for score, page, doc_name, sentence in selected:
                if sentence not in seen:
                    seen.add(sentence)
                    answer_parts.append(f"- **[Page {page}]**: \"{sentence}\"")

            answer_text = (
                f"Based on the document excerpts, here is the relevant information found:\n\n"
                + "\n\n".join(answer_parts) +
                "\n\n*(Extracted via DocuMind Hybrid Search in Local Mode)*"
            )

        citations = [
            {
                "document": r.chunk.document_name,
                "page": r.chunk.page_number,
                "excerpt": r.chunk.text[:180] + "...",
                "score": round(r.score, 3)
            }
            for r in search_results[:4]
        ]

        return {
            "answer": answer_text,
            "citations": citations
        }
