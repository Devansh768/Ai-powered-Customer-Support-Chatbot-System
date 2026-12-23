"""NLP & Machine Learning engine for customer support messages.

Capabilities:
- Text preprocessing (cleaning, tokenization, stopword removal, light stemming)
- Supervised ML intent classification (TF-IDF + Logistic Regression)
- Lexicon + negation/intensifier-aware sentiment & urgency analysis
- Entity extraction (Order IDs, emails, phone numbers, currency amounts)
- Automatic routing / human-escalation decision engine
- Cross-validated model evaluation metrics for transparency
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline

    SKLEARN_TEXT_AVAILABLE = True
except (ImportError, OSError):
    SKLEARN_TEXT_AVAILABLE = False

# Lightweight built-in stopwords so NLP runs offline immediately without NLTK downloads.
DEFAULT_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "of", "at", "by", "for",
        "with", "about", "against", "between", "into", "through", "during",
        "before", "after", "above", "below", "to", "from", "up", "down", "in",
        "out", "on", "off", "over", "under", "again", "further", "then", "once",
        "here", "there", "all", "any", "both", "each", "few", "more", "most",
        "other", "some", "such", "own", "same", "so", "than", "too", "very",
        "s", "t", "can", "will", "just", "should", "now", "i", "me", "my",
        "myself", "we", "our", "ours", "you", "your", "yours", "he", "him",
        "his", "she", "her", "it", "its", "they", "them", "their", "this",
        "that", "these", "those", "am", "and", "but", "if", "or", "because",
        "as", "until", "while", "please", "could", "would",
    }
)

POSITIVE_WORDS = frozenset(
    {
        "great", "good", "awesome", "amazing", "excellent", "happy", "love",
        "loved", "helpful", "fast", "quick", "thanks", "thank", "appreciate",
        "wonderful", "perfect", "solved", "fixed", "smooth", "easy", "nice",
        "best", "satisfied", "polite", "clear", "resolved", "brilliant",
    }
)

NEGATIVE_WORDS = frozenset(
    {
        "bad", "worst", "terrible", "horrible", "awful", "broken", "damaged",
        "defective", "delay", "delayed", "late", "lost", "missing", "wrong",
        "failed", "fail", "error", "crash", "crashes", "crashing", "locked",
        "declined", "twice", "duplicate", "scam", "fraud", "angry", "upset",
        "frustrated", "annoyed", "disappointed", "refund", "cancel", "slow",
        "stuck", "useless", "unacceptable", "problem", "issue", "complaint",
        "hate", "rude", "never", "unhappy",
    }
)

URGENT_MARKERS = frozenset(
    {
        "urgent", "immediately", "asap", "emergency", "now", "right now",
        "charged twice", "fraud", "unauthorized", "stolen", "scam",
        "unacceptable", "manager", "supervisor", "lawyer", "legal",
    }
)

NEGATIONS = frozenset({"not", "no", "never", "dont", "don't", "cant", "can't", "wont", "won't", "didnt", "didn't", "isnt", "isn't", "wasnt", "wasn't"})
INTENSIFIERS = frozenset({"very", "really", "extremely", "super", "completely", "totally", "so", "absolutely"})

HUMAN_ESCALATION_PATTERNS = [
    r"\bhuman\b",
    r"\breal person\b",
    r"\blive agent\b",
    r"\bsupport agent\b",
    r"\bmanager\b",
    r"\bsupervisor\b",
    r"\bescalat(e|ion)\b",
    r"\brepresentative\b",
    r"\bspeak to someone\b",
    r"\btalk to someone\b",
]


@dataclass
class SentimentResult:
    label: str  # Positive | Neutral | Negative | Urgent
    score: float  # -1.0 to 1.0
    urgency: str  # Low | Medium | High


@dataclass
class NLPAnalysis:
    original_text: str
    cleaned_text: str
    tokens: list[str]
    intent: str
    confidence: float
    top_intents: list[tuple[str, float]]
    sentiment: SentimentResult
    entities: dict[str, list[str]]
    needs_escalation: bool
    escalation_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "top_intents": [(i, round(p, 4)) for i, p in self.top_intents],
            "sentiment_label": self.sentiment.label,
            "sentiment_score": round(self.sentiment.score, 3),
            "urgency": self.sentiment.urgency,
            "entities": self.entities,
            "needs_escalation": self.needs_escalation,
            "escalation_reasons": self.escalation_reasons,
        }


def _light_stem(token: str) -> str:
    """Apply lightweight suffix stripping for better token generalization."""
    for suffix in ("ingly", "edly", "ing", "ied", "ies", "ment", "tion", "ness", "ers", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            if suffix == "ies":
                return token[:-3] + "y"
            if suffix == "ied":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def preprocess_text(text: str) -> tuple[str, list[str]]:
    """Normalize text and return cleaned string + filtered stemmed tokens."""
    lowered = text.lower().strip()
    # Preserve order IDs and apostrophe contractions cleanly
    cleaned = re.sub(r"[^a-z0-9\s'-]", " ", lowered)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    raw_tokens = re.findall(r"[a-z0-9']+", cleaned)
    tokens = [
        _light_stem(tok.replace("'", ""))
        for tok in raw_tokens
        if tok.replace("'", "") not in DEFAULT_STOPWORDS and len(tok) > 1
    ]
    return cleaned, tokens


def analyze_sentiment(text: str) -> SentimentResult:
    """Compute lexicon + negation/intensifier-aware sentiment and urgency."""
    lowered = text.lower()
    words = re.findall(r"[a-z']+", lowered)
    if not words:
        return SentimentResult(label="Neutral", score=0.0, urgency="Low")

    score_sum = 0.0
    hits = 0
    for idx, word in enumerate(words):
        polarity = 0.0
        if word in POSITIVE_WORDS:
            polarity = 1.0
        elif word in NEGATIVE_WORDS:
            polarity = -1.0

        if polarity != 0.0:
            hits += 1
            prev_window = words[max(0, idx - 2) : idx]
            if any(p in NEGATIONS for p in prev_window):
                polarity *= -0.9
            if any(p in INTENSIFIERS for p in prev_window):
                polarity *= 1.35
            score_sum += polarity

    # Boost signal from exclamation marks and ALL CAPS frustration
    if "!" in text and score_sum < 0:
        score_sum -= 0.35
    alpha_words = [w for w in text.split() if len(w) > 2 and w.isalpha()]
    if alpha_words and sum(1 for w in alpha_words if w.isupper()) >= 2:
        score_sum -= 0.45

    raw_score = score_sum / max(hits, 1) if hits > 0 else score_sum
    normalized = float(np.clip(raw_score, -1.0, 1.0))

    has_urgent_marker = any(marker in lowered for marker in URGENT_MARKERS)
    if has_urgent_marker or normalized <= -0.75:
        urgency = "High"
    elif normalized <= -0.25:
        urgency = "Medium"
    else:
        urgency = "Low"

    if has_urgent_marker and normalized <= 0.1:
        label = "Urgent"
    elif normalized >= 0.25:
        label = "Positive"
    elif normalized <= -0.2:
        label = "Negative"
    else:
        label = "Neutral"

    return SentimentResult(label=label, score=normalized, urgency=urgency)


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract structured support entities using regex patterns."""
    order_ids = sorted(set(re.findall(r"\bORD-\d{3,6}\b", text.upper())))
    emails = sorted(set(re.findall(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", text)))
    phones = sorted(set(re.findall(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b", text)))
    amounts = sorted(set(re.findall(r"\$\d+(?:\.\d{2})?", text)))

    entities: dict[str, list[str]] = {}
    if order_ids:
        entities["order_ids"] = order_ids
    if emails:
        entities["emails"] = emails
    if phones:
        entities["phones"] = phones
    if amounts:
        entities["amounts"] = amounts
    return entities


def _check_explicit_escalation(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pat, lowered) for pat in HUMAN_ESCALATION_PATTERNS)


def _extract_ngrams(text: str) -> list[str]:
    """Tokenize text into unigrams and bigrams for pure-Python TF-IDF/ML."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    unigrams = [tok for tok in cleaned.split() if len(tok) > 1]
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


class _PurePythonTFIDFClassifier:
    """Zero-DLL TF-IDF + Multinomial Naive Bayes/Centroid ML intent classifier."""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}
        self.classes_: list[str] = []
        self.class_priors: dict[str, float] = {}
        self.class_centroids: dict[str, dict[str, float]] = {}
        self.class_nb_logprob: dict[str, dict[str, float]] = {}
        self.class_nb_default: dict[str, float] = {}
        self.vocab_size: int = 0

    def _tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vec: dict[str, float] = {}
        for term, cnt in counts.items():
            if term in self.idf:
                tf = 1.0 + math.log(cnt)
                vec[term] = tf * self.idf[term]
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            vec = {k: v / norm for k, v in vec.items()}
        return vec

    def fit(self, texts: list[str], labels: list[str]) -> "_PurePythonTFIDFClassifier":
        n_docs = len(texts)
        tokenized = [_extract_ngrams(t) for t in texts]
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))

        self.idf = {
            term: math.log((1 + n_docs) / (1 + count)) + 1.0
            for term, count in df.items()
        }
        self.vocab_size = max(len(self.idf), 1)
        self.classes_ = sorted(set(labels))

        label_counts = Counter(labels)
        centroid_sums: dict[str, dict[str, float]] = {c: defaultdict(float) for c in self.classes_}
        nb_counts: dict[str, Counter[str]] = {c: Counter() for c in self.classes_}
        nb_totals: dict[str, int] = {c: 0 for c in self.classes_}

        for toks, lbl in zip(tokenized, labels):
            vec = self._tfidf_vector(toks)
            for term, val in vec.items():
                centroid_sums[lbl][term] += val
            nb_counts[lbl].update(toks)
            nb_totals[lbl] += len(toks)

        self.class_priors = {}
        self.class_centroids = {}
        self.class_nb_logprob = {}
        self.class_nb_default = {}
        alpha = 0.5
        for c in self.classes_:
            self.class_priors[c] = math.log((label_counts[c] + 1) / (n_docs + len(self.classes_)))
            csum = centroid_sums[c]
            cnorm = math.sqrt(sum(v * v for v in csum.values()))
            self.class_centroids[c] = {k: v / cnorm for k, v in csum.items()} if cnorm > 0 else {}
            denom = nb_totals[c] + alpha * self.vocab_size
            self.class_nb_default[c] = math.log(alpha / denom)
            self.class_nb_logprob[c] = {
                term: math.log((cnt + alpha) / denom)
                for term, cnt in nb_counts[c].items()
            }
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for text in texts:
            toks = _extract_ngrams(text)
            vec = self._tfidf_vector(toks)
            scores: list[float] = []
            for c in self.classes_:
                centroid = self.class_centroids[c]
                cos_sim = sum(v * centroid.get(t, 0.0) for t, v in vec.items())
                nb_lp = self.class_priors[c] + sum(
                    self.class_nb_logprob[c].get(t, self.class_nb_default[c]) for t in toks
                )
                # Normalize NB length effect and blend with cosine centroid similarity
                norm_nb = nb_lp / max(len(toks), 1)
                scores.append(5.5 * cos_sim + 0.65 * norm_nb)
            max_s = max(scores) if scores else 0.0
            exps = [math.exp(s - max_s) for s in scores]
            total = sum(exps) or 1.0
            rows.append([e / total for e in exps])
        return np.array(rows, dtype=float)

    def predict(self, texts: list[str]) -> list[str]:
        probs = self.predict_proba(texts)
        return [self.classes_[int(np.argmax(row))] for row in probs]


def _macro_f1_pure(y_true: list[str], y_pred: list[str]) -> float:
    classes = sorted(set(y_true) | set(y_pred))
    if not classes:
        return 0.0
    f1s: list[float] = []
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(classes)


class IntentClassifier:
    """Supervised ML intent classifier trained on knowledge base examples."""

    def __init__(self, knowledge_entries: list[dict[str, Any]]) -> None:
        self.knowledge_entries = knowledge_entries
        self.pipeline: Any = None
        self.backend: str = "sklearn" if SKLEARN_TEXT_AVAILABLE else "pure-python"
        self.classes_: list[str] = []
        self.training_samples: int = 0
        self.metrics: dict[str, Any] = {}
        self.train(knowledge_entries)

    def _build_dataset(self, entries: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
        texts: list[str] = []
        labels: list[str] = []
        for entry in entries:
            intent = entry.get("intent", "general")
            # Combine title, canonical question, tags, and curated examples
            title = entry.get("title", "")
            question = entry.get("question", "")
            tags = " ".join(entry.get("tags", []))
            if question:
                texts.append(question)
                labels.append(intent)
            if title:
                texts.append(f"{title} {tags}")
                labels.append(intent)
            for ex in entry.get("examples", []):
                texts.append(ex)
                labels.append(intent)
        return texts, labels

    def train(self, entries: list[dict[str, Any]]) -> dict[str, Any]:
        """Train TF-IDF ML intent classifier and compute cross-validated metrics."""
        self.knowledge_entries = entries
        texts, labels = self._build_dataset(entries)
        self.training_samples = len(texts)

        if len(set(labels)) < 2:
            self.pipeline = None
            self.classes_ = sorted(set(labels))
            self.metrics = {
                "accuracy": 1.0,
                "macro_f1": 1.0,
                "samples": len(texts),
                "intents": len(self.classes_),
                "backend": self.backend,
            }
            return self.metrics

        class_counts = {lbl: labels.count(lbl) for lbl in set(labels)}
        min_count = min(class_counts.values())

        if SKLEARN_TEXT_AVAILABLE:
            self.backend = "scikit-learn (TF-IDF + LogisticRegression)"
            self.pipeline = Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            sublinear_tf=True,
                            min_df=1,
                            lowercase=True,
                            strip_accents="unicode",
                        ),
                    ),
                    (
                        "clf",
                        LogisticRegression(
                            C=6.0,
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ]
            )
            if min_count >= 2:
                n_splits = min(5, min_count)
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                preds = cross_val_predict(self.pipeline, texts, labels, cv=cv)
                acc = float(accuracy_score(labels, preds))
                f1 = float(f1_score(labels, preds, average="macro"))
            else:
                acc = 0.0
                f1 = 0.0
            self.pipeline.fit(texts, labels)
            self.classes_ = list(self.pipeline.named_steps["clf"].classes_)
        else:
            self.backend = "Pure-Python ML (TF-IDF + Naive Bayes/Centroid)"
            n_splits = min(5, min_count) if min_count >= 2 else 0
            if n_splits >= 2:
                # Deterministic stratified k-fold split
                buckets: dict[str, list[int]] = defaultdict(list)
                for idx, lbl in enumerate(labels):
                    buckets[lbl].append(idx)
                folds: list[list[int]] = [[] for _ in range(n_splits)]
                for lbl in sorted(buckets):
                    for pos, idx in enumerate(buckets[lbl]):
                        folds[pos % n_splits].append(idx)

                y_true_all: list[str] = []
                y_pred_all: list[str] = []
                for f_idx in range(n_splits):
                    val_set = set(folds[f_idx])
                    tr_texts = [t for i, t in enumerate(texts) if i not in val_set]
                    tr_labels = [l for i, l in enumerate(labels) if i not in val_set]
                    val_texts = [texts[i] for i in folds[f_idx]]
                    val_labels = [labels[i] for i in folds[f_idx]]
                    fold_model = _PurePythonTFIDFClassifier().fit(tr_texts, tr_labels)
                    y_true_all.extend(val_labels)
                    y_pred_all.extend(fold_model.predict(val_texts))
                acc = sum(1 for yt, yp in zip(y_true_all, y_pred_all) if yt == yp) / max(len(y_true_all), 1)
                f1 = _macro_f1_pure(y_true_all, y_pred_all)
            else:
                acc = 0.0
                f1 = 0.0

            model = _PurePythonTFIDFClassifier().fit(texts, labels)
            self.pipeline = model
            self.classes_ = list(model.classes_)

        self.metrics = {
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "samples": len(texts),
            "intents": len(self.classes_),
            "class_counts": dict(sorted(class_counts.items())),
            "backend": self.backend,
        }
        return self.metrics

    def predict(self, text: str, top_k: int = 3) -> tuple[str, float, list[tuple[str, float]]]:
        """Predict intent label and calibrated class probabilities."""
        if self.pipeline is None or not text.strip():
            fallback = self.classes_[0] if self.classes_ else "general"
            return fallback, 0.0, [(fallback, 0.0)]

        probs = self.pipeline.predict_proba([text])[0]
        ranked_indices = np.argsort(probs)[::-1][:top_k]
        top_intents = [(self.classes_[i], float(probs[i])) for i in ranked_indices]
        best_intent, best_conf = top_intents[0]
        return best_intent, best_conf, top_intents


class NLPEngine:
    """Unified NLP + ML analyzer combining intent, sentiment, entities, and routing."""

    def __init__(
        self,
        knowledge_entries: list[dict[str, Any]],
        confidence_threshold: float = 0.28,
        sentiment_threshold: float = -0.55,
    ) -> None:
        self.classifier = IntentClassifier(knowledge_entries)
        self.confidence_threshold = confidence_threshold
        self.sentiment_threshold = sentiment_threshold

    def retrain(self, knowledge_entries: list[dict[str, Any]]) -> dict[str, Any]:
        return self.classifier.train(knowledge_entries)

    def analyze(self, text: str) -> NLPAnalysis:
        cleaned, tokens = preprocess_text(text)
        intent, confidence, top_intents = self.classifier.predict(text)
        sentiment = analyze_sentiment(text)
        entities = extract_entities(text)

        escalation_reasons: list[str] = []
        if _check_explicit_escalation(text) or intent == "human_agent":
            escalation_reasons.append("Customer requested a human support agent.")
        if sentiment.urgency == "High":
            escalation_reasons.append("High urgency or critical issue detected.")
        if sentiment.score <= self.sentiment_threshold:
            escalation_reasons.append("Strongly negative customer sentiment detected.")
        # Don't escalate simple order lookups where an order ID was provided
        if confidence < self.confidence_threshold and "order_ids" not in entities:
            escalation_reasons.append(f"Low AI intent confidence ({confidence:.0%}).")

        return NLPAnalysis(
            original_text=text,
            cleaned_text=cleaned,
            tokens=tokens,
            intent=intent,
            confidence=confidence,
            top_intents=top_intents,
            sentiment=sentiment,
            entities=entities,
            needs_escalation=len(escalation_reasons) > 0,
            escalation_reasons=escalation_reasons,
        )
