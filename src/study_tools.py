"""
Study & Learning Tools for DocuMind.
Generates flashcards, interactive quizzes, and Anki/CSV export formats
tailored for students, researchers, and exam preparation.
"""

import io
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import pandas as pd

from src.document_parser import ParsedDocument
from src.llm_client import LLMClient


@dataclass
class Flashcard:
    id: int
    front: str  # Question or Term
    back: str   # Answer or Definition
    page: int
    category: str = "Concept"


@dataclass
class QuizQuestion:
    id: int
    question: str
    options: List[str]
    correct_option_index: int
    explanation: str
    page: int


class StudyTools:
    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm = llm_client

    def generate_flashcards(self, doc: ParsedDocument, num_cards: int = 8) -> List[Flashcard]:
        """Generate flashcards for active recall and exam preparation."""
        if self.llm and self.llm.is_available():
            try:
                prompt = f"""You are a master study coach. Based on this document, create {num_cards} high-yield study flashcards.
Each flashcard must test a core concept, definition, mechanism, or critical fact.
Return ONLY a valid JSON array of objects with keys:
"front" (question or concept to define),
"back" (concise, clear answer/explanation),
"page" (integer page number if known, otherwise 1),
"category" (e.g. "Definition", "Formula", "Mechanism", "Core Concept")

Document Text:
{doc.full_text[:20000]}
"""
                res = self.llm.generate(prompt=prompt, temperature=0.2)
                clean_json = re.sub(r"^```(?:json)?\s*", "", res.strip(), flags=re.MULTILINE)
                clean_json = re.sub(r"```$", "", clean_json.strip())
                data = json.loads(clean_json)
                if isinstance(data, list):
                    cards = []
                    for idx, item in enumerate(data):
                        cards.append(Flashcard(
                            id=idx + 1,
                            front=item.get("front", ""),
                            back=item.get("back", ""),
                            page=int(item.get("page", 1)),
                            category=item.get("category", "Concept")
                        ))
                    return cards
            except Exception:
                pass

        # Heuristic fallback generator
        cards = []
        card_id = 1
        # Extract sentences with definitions or key assertions
        pattern = re.compile(r"\b([A-Z][a-zA-Z0-9_\-\s]{2,30})\b\s+(?:is defined as|is|are|means|refers to)\s+([^.\n]{20,200}\.)")
        for page in doc.pages:
            for match in pattern.finditer(page.text):
                term = match.group(1).strip()
                defn = match.group(2).strip()
                if len(term.split()) <= 5:
                    cards.append(Flashcard(
                        id=card_id,
                        front=f"What is {term}?",
                        back=f"{term} {defn}",
                        page=page.page_number,
                        category="Definition"
                    ))
                    card_id += 1
                if len(cards) >= num_cards:
                    break
            if len(cards) >= num_cards:
                break

        # Fallback if text didn't match definitions
        if not cards:
            for idx, p in enumerate(doc.pages[:num_cards]):
                words = p.text.split()
                if len(words) > 30:
                    cards.append(Flashcard(
                        id=idx + 1,
                        front=f"Key Concept from Page {p.page_number}",
                        back=" ".join(words[:40]) + "...",
                        page=p.page_number,
                        category="Concept"
                    ))

        return cards

    def generate_quiz(self, doc: ParsedDocument, num_questions: int = 5) -> List[QuizQuestion]:
        """Generate multiple choice practice quiz questions with answer keys."""
        if self.llm and self.llm.is_available():
            try:
                prompt = f"""You are an expert exam creator. Generate {num_questions} multiple-choice quiz questions based on this document.
Return ONLY a valid JSON array of objects with keys:
"question": string,
"options": array of exactly 4 strings [option A, option B, option C, option D],
"correct_option_index": integer (0, 1, 2, or 3 representing the correct answer index),
"explanation": string explaining why the answer is correct and citing document facts,
"page": integer (page number source)

Document Text:
{doc.full_text[:20000]}
"""
                res = self.llm.generate(prompt=prompt, temperature=0.2)
                clean_json = re.sub(r"^```(?:json)?\s*", "", res.strip(), flags=re.MULTILINE)
                clean_json = re.sub(r"```$", "", clean_json.strip())
                data = json.loads(clean_json)
                if isinstance(data, list):
                    questions = []
                    for idx, q in enumerate(data):
                        questions.append(QuizQuestion(
                            id=idx + 1,
                            question=q.get("question", ""),
                            options=q.get("options", []),
                            correct_option_index=int(q.get("correct_option_index", 0)),
                            explanation=q.get("explanation", ""),
                            page=int(q.get("page", 1))
                        ))
                    return questions
            except Exception:
                pass

        # Fallback quiz generator
        return [
            QuizQuestion(
                id=1,
                question=f"What is the primary subject addressed in '{doc.filename}'?",
                options=[
                    f"Comprehensive analysis of {doc.filename.split('.')[0]}",
                    "Unrelated historical overview",
                    "Generic programming syntax tutorial",
                    "External financial audit report"
                ],
                correct_option_index=0,
                explanation=f"The uploaded document focuses specifically on {doc.filename}.",
                page=1
            ),
            QuizQuestion(
                id=2,
                question=f"According to the document statistics, how many pages does '{doc.filename}' contain?",
                options=[
                    f"{doc.total_pages} page(s)",
                    f"{doc.total_pages + 5} pages",
                    f"{max(1, doc.total_pages - 3)} pages",
                    "100 pages"
                ],
                correct_option_index=0,
                explanation=f"The document parser verified exactly {doc.total_pages} pages.",
                page=1
            )
        ]

    @staticmethod
    def export_flashcards_csv(flashcards: List[Flashcard]) -> str:
        """Export flashcards to Anki-compatible CSV format."""
        data = [
            {"Front": card.front, "Back": card.back, "Page": card.page, "Category": card.category}
            for card in flashcards
        ]
        df = pd.DataFrame(data)
        return df.to_csv(index=False)
