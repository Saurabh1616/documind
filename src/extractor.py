"""
Information Extractor for DocuMind.
Extracts structured data: Entities, Dates, Deadlines, Metrics, Tables,
Action Items, and Technical Glossaries with CSV/JSON exports.
"""

import json
import re
from typing import Any, Dict, List, Optional
import pandas as pd

from src.document_parser import ParsedDocument
from src.llm_client import LLMClient


class InformationExtractor:
    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm = llm_client

    def extract_all(self, doc: ParsedDocument) -> Dict[str, Any]:
        """Extract all structured data categories from the document."""
        return {
            "entities": self.extract_entities(doc),
            "tables": self.extract_tables(doc),
            "action_items": self.extract_action_items(doc),
            "glossary": self.extract_glossary(doc)
        }

    def extract_entities(self, doc: ParsedDocument) -> Dict[str, List[Dict[str, Any]]]:
        """Extract dates, numbers, percentages, emails, and key terms."""
        dates = []
        metrics = []
        emails = []
        urls = []

        date_pattern = re.compile(
            r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}|\d{4}-\d{2}-\d{2})\b",
            re.IGNORECASE
        )
        metric_pattern = re.compile(
            r"(?:[\$€£₹]\s*)?\b\d+(?:\.\d+)?(?:\s*(?:%|percent|billion|million|thousand|kg|GB|MB|ms|s|hours|users|items)\b|%)",
            re.IGNORECASE
        )
        email_pattern = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
        url_pattern = re.compile(r"https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+[^\s]*")

        for page in doc.pages:
            # Dates
            for match in date_pattern.finditer(page.text):
                dates.append({"value": match.group(), "page": page.page_number})
            # Metrics
            for match in metric_pattern.finditer(page.text):
                metrics.append({"value": match.group(), "page": page.page_number})
            # Emails
            for match in email_pattern.finditer(page.text):
                emails.append({"value": match.group(), "page": page.page_number})
            # URLs
            for match in url_pattern.finditer(page.text):
                urls.append({"value": match.group(), "page": page.page_number})

        # Deduplicate while preserving page numbers
        def dedupe(items):
            seen = set()
            res = []
            for item in items:
                k = (item["value"].strip(), item["page"])
                if k not in seen:
                    seen.add(k)
                    res.append(item)
            return res[:30]

        return {
            "dates": dedupe(dates),
            "metrics": dedupe(metrics),
            "emails": dedupe(emails),
            "urls": dedupe(urls)
        }

    def extract_tables(self, doc: ParsedDocument) -> List[Dict[str, Any]]:
        """Extract structured tables found in PDF or text."""
        tables_result = []

        # Check native tables parsed by PyMuPDF / docx
        table_id = 1
        for page in doc.pages:
            for raw_tab in page.tables:
                if not raw_tab or len(raw_tab) < 2:
                    continue
                # First row as header if valid
                headers = [str(col).strip() if str(col).strip() else f"Col_{i+1}" for i, col in enumerate(raw_tab[0])]
                rows = []
                for r in raw_tab[1:]:
                    # Pad or trim row
                    padded = [str(c).strip() for c in r]
                    if len(padded) < len(headers):
                        padded += [""] * (len(headers) - len(padded))
                    rows.append(padded[:len(headers)])

                try:
                    df = pd.DataFrame(rows, columns=headers)
                    # Filter out mostly empty dataframes
                    if not df.empty and df.shape[1] > 1:
                        tables_result.append({
                            "table_id": table_id,
                            "page": page.page_number,
                            "df": df,
                            "csv": df.to_csv(index=False),
                            "json": df.to_json(orient="records")
                        })
                        table_id += 1
                except Exception:
                    continue

        # If no native tables found, look for text-based markdown or pipe tables
        if not tables_result:
            for page in doc.pages:
                pipe_lines = [l.strip() for l in page.text.split("\n") if "|" in l and len(l) > 5]
                if len(pipe_lines) >= 3:
                    try:
                        parsed_rows = [[c.strip() for c in line.split("|") if c.strip()] for line in pipe_lines]
                        if parsed_rows and len(parsed_rows[0]) > 1:
                            headers = parsed_rows[0]
                            # skip delimiter row if present (e.g. ---|---)
                            data_rows = [r for r in parsed_rows[1:] if not all(c.startswith("-") for c in r)]
                            if data_rows:
                                df = pd.DataFrame(data_rows, columns=headers[:len(data_rows[0])])
                                tables_result.append({
                                    "table_id": table_id,
                                    "page": page.page_number,
                                    "df": df,
                                    "csv": df.to_csv(index=False),
                                    "json": df.to_json(orient="records")
                                })
                                table_id += 1
                    except Exception:
                        pass

        return tables_result

    def extract_action_items(self, doc: ParsedDocument) -> List[Dict[str, Any]]:
        """Extract actionable tasks, deadlines, and responsibilities."""
        if self.llm and self.llm.is_available():
            try:
                prompt = f"""Review the following document and identify all action items, tasks, compliance requirements, or next steps.
Return a valid JSON array of objects with keys: "task", "owner", "priority" (High/Medium/Low), "page" (number or "General"), and "deadline".
Only return valid JSON array, with no other commentary.

Document Sample:
{doc.full_text[:20000]}
"""
                res = self.llm.generate(prompt=prompt, temperature=0.1)
                clean_json = re.sub(r"^```(?:json)?\s*", "", res.strip(), flags=re.MULTILINE)
                clean_json = re.sub(r"```$", "", clean_json.strip())
                data = json.loads(clean_json)
                if isinstance(data, list):
                    return data
            except Exception:
                pass

        # Regex heuristic fallback
        action_keywords = ["must", "shall", "required to", "responsible for", "action item", "deadline", "deliverable", "to be completed", "due by", "assignment"]
        actions = []
        for page in doc.pages:
            sentences = re.split(r"(?<=[.!?])\s+", page.text)
            for s in sentences:
                s_lower = s.lower()
                for kw in action_keywords:
                    if kw in s_lower and len(s.strip()) > 20:
                        priority = "High" if ("must" in s_lower or "deadline" in s_lower or "due" in s_lower) else "Medium"
                        actions.append({
                            "task": s.strip(),
                            "owner": "Team / Specified Assignee",
                            "priority": priority,
                            "page": page.page_number,
                            "deadline": "As noted in text"
                        })
                        break
        return actions[:15]

    def extract_glossary(self, doc: ParsedDocument) -> List[Dict[str, str]]:
        """Extract key technical definitions and domain vocabulary."""
        if self.llm and self.llm.is_available():
            try:
                prompt = f"""Review the following document and extract 8 to 15 key technical terms, acronyms, or concepts with concise definitions.
Return a valid JSON array of objects with keys: "term", "definition", "page".
Only return the valid JSON array, with no extra commentary.

Document Text Sample:
{doc.full_text[:20000]}
"""
                res = self.llm.generate(prompt=prompt, temperature=0.1)
                clean_json = re.sub(r"^```(?:json)?\s*", "", res.strip(), flags=re.MULTILINE)
                clean_json = re.sub(r"```$", "", clean_json.strip())
                data = json.loads(clean_json)
                if isinstance(data, list):
                    return data
            except Exception:
                pass

        # Local fallback heuristic: find capitalized phrases followed by "is", "refers to", "means"
        pattern = re.compile(r"\b([A-Z][a-zA-Z0-9_\-\s]{2,25})\b\s+(?:is defined as|refers to|means|represents|is an?)\s+([^.\n]{15,180}\.)")
        glossary = []
        for page in doc.pages:
            for match in pattern.finditer(page.text):
                term = match.group(1).strip()
                defn = match.group(2).strip()
                if len(term.split()) <= 4:
                    glossary.append({
                        "term": term,
                        "definition": defn,
                        "page": str(page.page_number)
                    })
        # Deduplicate
        seen = set()
        res = []
        for g in glossary:
            if g["term"].lower() not in seen:
                seen.add(g["term"].lower())
                res.append(g)
        return res[:12]
