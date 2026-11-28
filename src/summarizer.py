"""
Summarizer Module for DocuMind.
Generates multi-persona summaries (Executive, Academic, Student, TL;DR)
with both LLM-powered and offline extractive algorithms.
"""

import re
from typing import Dict, List, Optional
from src.document_parser import ParsedDocument
from src.llm_client import LLMClient


class DocumentSummarizer:
    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm = llm_client

    def summarize(
        self,
        doc: ParsedDocument,
        persona: str = "executive",
        length: str = "balanced"
    ) -> Dict[str, str]:
        """
        Generate document summary according to chosen persona and length.
        Personas: 'executive', 'academic', 'student', 'tldr', 'section_by_section'
        Lengths: 'concise', 'balanced', 'detailed'
        """
        if self.llm and self.llm.is_available():
            try:
                return self._llm_summarize(doc, persona, length)
            except Exception as e:
                # Fallback to local extractive summarizer if LLM request fails
                pass

        return self._local_extractive_summarize(doc, persona, length)

    def _llm_summarize(self, doc: ParsedDocument, persona: str, length: str) -> Dict[str, str]:
        # Truncate text if needed to fit context window safely (~25,000 words max)
        doc_sample = doc.full_text[:35000]

        length_instructions = {
            "concise": "Keep the summary tight, high-impact, and under 300 words.",
            "balanced": "Provide a well-structured summary of approximately 500-750 words.",
            "detailed": "Provide an in-depth, thorough analysis of 1000+ words with extensive details and section breakdowns."
        }.get(length, "Provide a balanced, structured summary.")

        persona_prompts = {
            "executive": f"""You are an executive analyst preparing a high-level briefing for leadership and corporate professionals.
Review the following document and generate an Executive Summary with these exact Markdown headers:
# 📊 Executive Briefing: {doc.filename}
## 1. Bottom Line Up Front (BLUF)
(2-3 high-impact sentences highlighting core conclusion and importance)
## 2. Key Strategic Findings & Metrics
(Bulleted insights with numbers, percentages, dates, and page citations)
## 3. Risk & Compliance Analysis
(Identified risks, liabilities, or uncertainties noted in the document)
## 4. Actionable Next Steps & Decision Matrix
(Prioritized table or list of concrete actions)

Document Details: {doc.total_pages} pages, {doc.total_words} words.
{length_instructions}

Document Text:
{doc_sample}
""",
            "academic": f"""You are a senior peer-reviewer and research scholar.
Review the following document and provide an Academic Research Synthesis with these exact Markdown headers:
# 🔬 Research Synthesis: {doc.filename}
## 1. Problem Statement & Research Questions
(Core scientific or theoretical problem being addressed)
## 2. Methodology & Theoretical Framework
(Architecture, experimental setup, datasets, or mathematical basis)
## 3. Key Findings & Empirical Results
(Main contributions, statistical significance, comparative baselines, citing exact pages)
## 4. Stated Limitations & Threats to Validity
(Constraints, edge cases, assumptions mentioned by authors)
## 5. Future Research Opportunities & Citations
(Open questions and scholarly implications)

Document Details: {doc.total_pages} pages, {doc.total_words} words.
{length_instructions}

Document Text:
{doc_sample}
""",
            "student": f"""You are an award-winning university professor and tutor creating a master study guide for students.
Review the following document and construct a Comprehensive Study Guide with these exact Markdown headers:
# 🎓 Master Study Guide: {doc.filename}
## 1. Big Picture / Central Theme
(Simple, intuitive explanation of the entire topic in plain English)
## 2. Essential Concepts & Definitions Glossary
(List key technical terms, bolded, with clear 1-2 sentence definitions and page references)
## 3. Core Principles, Formulas & Rules
(Key mechanisms, equations, or step-by-step procedures explained)
## 4. Common Pitfalls & Exam Traps
(Subtle distinctions students often confuse)
## 5. Quick Knowledge Check / Review Questions
(4 high-yield review questions with hidden or bulleted answers to test comprehension)

Document Details: {doc.total_pages} pages, {doc.total_words} words.
{length_instructions}

Document Text:
{doc_sample}
""",
            "tldr": f"""Generate a rapid 60-Second TL;DR Executive Digest for {doc.filename}.
Use this exact format:
# ⚡ 60-Second Digest: {doc.filename}
### 🎯 The Core Takeaway
(One sentence summary)
### 📌 Top 5 Essential Facts
1. ...
2. ...
3. ...
4. ...
5. ...
### 💡 Who Should Read This & Why

Document Text:
{doc_sample}
""",
            "section_by_section": f"""Generate a chronological Section-by-Section / Page-by-Page Digest of {doc.filename}.
Go through each main section or page group, summarizing the key theme and takeaways.
Document Text:
{doc_sample}
"""
        }

        prompt = persona_prompts.get(persona, persona_prompts["executive"])
        system_inst = "You are DocuMind's specialized document summarization engine. Always cite page numbers when referencing facts."
        summary_text = self.llm.generate(prompt=prompt, system_instruction=system_inst, temperature=0.1)

        return {
            "title": f"{persona.capitalize()} Summary - {doc.filename}",
            "persona": persona,
            "content": summary_text,
            "mode": "AI Generated (LLM)"
        }

    def _local_extractive_summarize(self, doc: ParsedDocument, persona: str, length: str) -> Dict[str, str]:
        """Local extractive summarizer using sentence significance scoring."""
        sentences: List[tuple] = []  # (score, page_num, text)

        # Count frequencies of significant words
        words = re.findall(r"\b[a-zA-Z]{4,}\b", doc.full_text.lower())
        word_freq: Dict[str, int] = {}
        stop_words = {
            "this", "that", "with", "from", "have", "were", "which", "their", "there",
            "about", "would", "these", "other", "could", "first", "after", "also", "into"
        }
        for w in words:
            if w not in stop_words:
                word_freq[w] = word_freq.get(w, 0) + 1

        max_freq = max(word_freq.values()) if word_freq else 1

        for page in doc.pages:
            raw_sentences = re.split(r"(?<=[.!?])\s+", page.text)
            for idx, s in enumerate(raw_sentences):
                s_clean = s.strip()
                if len(s_clean) < 30 or len(s_clean) > 350:
                    continue

                # Score based on frequency of words, sentence position, numbers
                s_words = re.findall(r"\b[a-zA-Z]{4,}\b", s_clean.lower())
                freq_score = sum((word_freq.get(w, 0) / max_freq) for w in s_words)
                pos_score = 1.3 if idx == 0 else 1.0
                num_score = 1.2 if re.search(r"\b\d+(\.\d+)?%?\b", s_clean) else 1.0

                total_score = (freq_score / (len(s_words) + 1)) * pos_score * num_score
                sentences.append((total_score, page.page_number, s_clean))

        sentences.sort(key=lambda x: x[0], reverse=True)

        target_count = 5 if length == "concise" else 10 if length == "balanced" else 16
        selected = sentences[:target_count]
        # Sort by page order
        selected.sort(key=lambda x: x[1])

        sections_md = []
        for score, page_num, s_text in selected:
            sections_md.append(f"- **[Page {page_num}]**: {s_text}")

        digest_body = "\n\n".join(sections_md)

        header_titles = {
            "executive": "Executive Key Findings",
            "academic": "Research Findings & Methodology Excerpts",
            "student": "Key Concepts & Study Notes",
            "tldr": "60-Second Quick Highlights",
            "section_by_section": "Chronological Document Digest"
        }

        content = f"""# 📄 {header_titles.get(persona, 'Document Summary')}: {doc.filename}
*Generated via DocuMind Hybrid Extractive Engine (Local Mode)*

### Overview Statistics
- **Total Pages**: {doc.total_pages}
- **Total Words**: {doc.total_words:,}
- **Estimated Reading Time**: {doc.reading_time_minutes} minutes

---

### Core Passages & Extracted Insights
{digest_body}

> [!NOTE]
> *For natural-language executive synthesis, connect a free Gemini API key in the sidebar.*
"""
        return {
            "title": f"{persona.capitalize()} Summary - {doc.filename}",
            "persona": persona,
            "content": content,
            "mode": "Local Extractive Engine"
        }
