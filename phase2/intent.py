"""Offline Intent Recognition & Slot Extraction (Module 1 - Agent Perception).

Uses scikit-learn TF-IDF + cosine similarity combined with regex patterns.
Runs 100% offline with zero LLM / external API calls.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MONTH_NUM = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

# Training examples per intent for TF-IDF + cosine similarity
INTENT_EXAMPLES: dict[str, list[str]] = {
    "over_budget": [
        "am i over budget on groceries",
        "did i exceed my dining out budget",
        "did my expenses exceed the limit",
        "exceeded budget limit",
        "check if shopping is over limit",
        "budget status for transport",
        "am i overspending on food delivery",
        "am i spending too much on groceries",
        "am i spending too much on rent",
        "am i spending more than my budget on groceries",
        "am i spending more than i should",
        "which category is over budget",
    ],
    "within_budget": [
        "am i within budget on groceries",
        "am i within budget",
        "within budget for groceries",
        "did i stay under my limit for dining out",
        "is my transport spending under budget",
        "is rent within budget",
        "am i safe on my rent budget",
    ],
    "savings_health": [
        "is my savings rate healthy",
        "how is my savings health this month",
        "did i save enough last month",
        "what is my savings rate",
        "are my finances healthy based on savings",
    ],
    "spending_summary": [
        "how much did i spend on groceries",
        "what is my total spend in january",
        "show my expenses for dining out",
        "how much money went to transport",
        "total spending this month",
    ],
    "subscriptions": [
        "what are my active subscriptions",
        "do i have recurring payments like netflix",
        "check if spotify is an active subscription",
        "show my recurring bills and emis",
        "which merchants charge me every month",
    ],
    "anomalies": [
        "are there any unusual transactions",
        "do i have suspicious or duplicate charges",
        "check for spending anomalies or fraud",
        "which transactions look abnormal",
    ],
    "forecast": [
        "what will i spend next month",
        "forecast my upcoming expenses",
        "predict next month spending for groceries",
        "how much am i projected to spend",
    ],
    "app_faq": [
        "is my data private and safe",
        "how do i upload a bank statement csv",
        "how does category correction work",
        "how are anomalies detected in this app",
        "does this work offline without internet",
    ],
}


@dataclass
class IntentResult:
    intent: str
    confidence: float
    slots: dict[str, str] = field(default_factory=dict)


_CUSTOM_STOP_WORDS = [
    "a", "an", "the", "i", "me", "my", "is", "are", "am", "do", "did",
    "to", "of", "on", "in", "for", "with", "tell", "about", "there",
]

_PEER_COMPARISON_PATTERN = re.compile(
    r"\b(?:average person|average people|average household|other people|"
    r"people like me|compared (?:to|with) (?:other people|others)|"
    r"than (?:most|other) people)\b"
)


class IntentRecognizer:
    """Offline TF-IDF + cosine similarity intent classifier with regex slot extraction."""

    def __init__(self, threshold: float = 0.25) -> None:
        self.threshold = threshold
        self._labels: list[str] = []
        corpus: list[str] = []
        for intent, phrases in INTENT_EXAMPLES.items():
            for p in phrases:
                self._labels.append(intent)
                corpus.append(p)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words=_CUSTOM_STOP_WORDS)
        self._matrix = self._vectorizer.fit_transform(corpus)

    def extract_slots(
        self,
        text: str,
        known_categories: list[str] | None = None,
        known_merchants: list[str] | None = None,
        known_months: list[str] | None = None,
    ) -> dict[str, str]:
        """Extract category, merchant, month, and numeric amount slots from user text."""
        q = text.lower()
        slots: dict[str, str] = {}

        # Category slot (case-insensitive match against known categories)
        for cat in sorted(known_categories or [], key=len, reverse=True):
            if re.search(rf"\b{re.escape(cat.lower())}\b", q):
                slots["category"] = cat
                break

        # Merchant slot
        for merch in sorted(known_merchants or [], key=len, reverse=True):
            if re.search(rf"\b{re.escape(merch.lower())}\b", q):
                slots["merchant"] = merch
                break

        # Explicit YYYY-MM
        ym = re.search(r"\b(20\d{2}-\d{2})\b", q)
        if ym:
            slots["month"] = ym.group(1)
        else:
            for name, num in MONTH_NUM.items():
                if re.search(rf"\b{name}\b", q):
                    matched = [m for m in (known_months or []) if m.endswith(f"-{num:02d}")]
                    slots["month"] = matched[-1] if matched else f"month:{num:02d}"
                    break
            if "last month" in q and known_months:
                slots["month"] = sorted(known_months)[-1]

        # Numeric threshold if user mentioned an amount
        amt = re.search(r"(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)", q)
        if amt and not re.search(r"\b20\d{2}\b", amt.group(1)):
            slots["amount"] = amt.group(1).replace(",", "")

        return slots

    def classify(
        self,
        text: str,
        known_categories: list[str] | None = None,
        known_merchants: list[str] | None = None,
        known_months: list[str] | None = None,
    ) -> IntentResult:
        """Classify a user query into a domain intent + extracted slots."""
        cleaned = text.strip()
        q = cleaned.lower()
        slots = self.extract_slots(cleaned, known_categories, known_merchants, known_months)

        # High-precision conversational / meta intents first
        if re.fullmatch(r"(hi|hello|hey|namaste|good (morning|afternoon|evening))[!.\s]*", q):
            return IntentResult(intent="greeting", confidence=1.0, slots=slots)
        if re.search(r"^(why|how did you|explain|show proof|prove it|rule|reason)\b", q) or q in {"why?", "why"}:
            return IntentResult(intent="why", confidence=1.0, slots=slots)
        if re.search(r"\b(help|what can you do|commands|capabilities)\b", q):
            return IntentResult(intent="help", confidence=1.0, slots=slots)
        if _PEER_COMPARISON_PATTERN.search(q):
            return IntentResult(intent="out_of_domain", confidence=0.0, slots=slots)

        vec = self._vectorizer.transform([q])
        sims = cosine_similarity(vec, self._matrix)[0]
        best_idx = int(sims.argmax())
        best_score = float(sims[best_idx])
        best_intent = self._labels[best_idx]

        # Keyword reinforcement for short queries (e.g., "Groceries?")
        if best_score < self.threshold and slots.get("category") and len(q.split()) <= 3:
            return IntentResult(intent="over_budget", confidence=0.5, slots=slots)

        if best_score < self.threshold:
            return IntentResult(intent="out_of_domain", confidence=best_score, slots=slots)

        return IntentResult(intent=best_intent, confidence=round(best_score, 4), slots=slots)
