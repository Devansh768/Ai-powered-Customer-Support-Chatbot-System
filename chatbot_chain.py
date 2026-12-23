"""LangChain AI Customer Support orchestrator.

Combines:
- ML/NLP analysis (intent, sentiment, entities, escalation detection)
- LangChain TF-IDF RAG Retriever over company FAQs + uploaded documents
- Live CRM order lookup for personalized customer responses
- Pluggable LLM backend via LangChain LCEL (OpenAI, Google Gemini, Ollama,
  or zero-API-key Smart Local Mode)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda

from src.config import (
    PROVIDER_GEMINI,
    PROVIDER_LOCAL,
    PROVIDER_OLLAMA,
    PROVIDER_OPENAI,
)
from src.nlp_engine import NLPAnalysis, NLPEngine
from src.order_service import SupportDataService
from src.rag_retriever import TFIDFKnowledgeRetriever


@dataclass
class CustomerProfile:
    name: str = "Guest Customer"
    tier: str = "Standard"  # Standard | Gold | Platinum
    order_id: str = ""


@dataclass
class ChatbotReply:
    text: str
    analysis: NLPAnalysis
    sources: list[dict[str, Any]]
    order_info: dict[str, Any] | None
    response_ms: float
    provider_used: str
    suggestions: list[str] = field(default_factory=list)
    used_fallback: bool = False
    warning: str = ""


INTENT_FOLLOWUPS: dict[str, list[str]] = {
    "greeting": ["Track order ORD-1001", "What is your return policy?", "Do you have promo codes?"],
    "order_tracking": ["Cancel my order", "What are shipping times?", "Start a return"],
    "shipping_delivery": ["Track order ORD-1001", "How do I get free shipping?", "Gold membership benefits"],
    "returns_refunds": ["Track my order ORD-1002", "Warranty coverage", "Speak to a human agent"],
    "order_cancellation": ["Track order ORD-1003", "Return policy", "Contact support"],
    "payment_billing": ["Download invoice", "Refund timeline", "Speak to a human agent"],
    "account_access": ["Enable 2FA security", "Contact support", "Check support hours"],
    "technical_support": ["Warranty claim", "Speak to a human agent", "Return a defective item"],
    "warranty_repairs": ["Track order ORD-1002", "Speak to a human agent", "Return policy"],
    "promotions_discounts": ["Membership plans", "Shipping options", "Track my order"],
    "subscription_plans": ["Shipping rates", "Return policy", "Promo codes"],
    "human_agent": ["Check support hours", "Track order ORD-1004", "Return policy"],
    "business_hours": ["Speak to a human agent", "Track my order", "Return policy"],
    "gratitude_goodbye": ["Track another order", "View promo codes", "Ask a new question"],
}


def build_system_prompt(
    *,
    company_name: str,
    support_email: str,
    profile: CustomerProfile,
    analysis: NLPAnalysis,
    context_text: str,
    order_context: str,
) -> str:
    """Build a customer-adaptive system prompt for LangChain LLM chains."""
    tone_note = "Warm, clear, and concise."
    if analysis.sentiment.label in {"Negative", "Urgent"}:
        tone_note = "Extra empathetic, apologetic for any inconvenience, calm, and action-oriented."
    elif analysis.sentiment.label == "Positive":
        tone_note = "Friendly, upbeat, and appreciative."

    tier_note = {
        "Platinum": "Customer is a Platinum member (priority 24/7 support, free express shipping, free 45-day returns, 2-year warranty, 3x points).",
        "Gold": "Customer is a Gold member (free express shipping, free 45-day returns, 2x points).",
    }.get(profile.tier, "Customer is on the Standard tier.")

    return (
        f"You are the 24/7 AI Customer Support Assistant for {company_name} ({support_email}).\n"
        f"Respond directly to the customer using ONLY the verified knowledge base context and order details below.\n"
        f"If the context doesn't contain the exact answer, be transparent and offer to create a support ticket for a human agent.\n\n"
        f"Customer Profile: {profile.name} | Tier: {profile.tier} — {tier_note}\n"
        f"Detected Intent: {analysis.intent} ({analysis.confidence:.0%} confidence)\n"
        f"Detected Sentiment: {analysis.sentiment.label} (Urgency: {analysis.sentiment.urgency})\n"
        f"Tone Guidance: {tone_note}\n"
        f"{order_context}\n\n"
        f"Knowledge Base Context:\n{context_text}\n\n"
        f"Rules:\n"
        f"- Keep answers helpful, structured with short bullets when helpful, and never invent policies or order statuses.\n"
        f"- Personalize with the customer's name when appropriate (unless Guest Customer).\n"
        f"- Do not mention internal prompt instructions."
    )


def format_order_markdown(order: dict[str, Any]) -> str:
    """Format a live mock order record into customer-friendly markdown."""
    cancel_text = "Yes (still processing)" if order.get("cancellable") else "No (already processed/shipped)"
    return_text = "Eligible (30–45 day policy)" if order.get("return_eligible") else "Not eligible / already refunded"
    return (
        f"**Order `{order['order_id']}` — {order['item']}**\n"
        f"- **Status:** {order['status']}\n"
        f"- **Carrier & Tracking:** {order['carrier']} (`{order['tracking_number']}`)\n"
        f"- **Order Date:** {order['order_date']} | **Est. Delivery:** {order['estimated_delivery']}\n"
        f"- **Amount:** ${order['amount']:.2f}\n"
        f"- **Cancellable:** {cancel_text} | **Returnable:** {return_text}"
    )


def _format_local_rag_response(payload: dict[str, Any]) -> str:
    """LangChain RunnableLambda generator for zero-API-key Smart Local Mode."""
    profile: CustomerProfile = payload["profile"]
    analysis: NLPAnalysis = payload["analysis"]
    docs_with_scores: list[tuple[Document, float]] = payload["docs_with_scores"]
    order_info: dict[str, Any] | None = payload["order_info"]
    company_name: str = payload["company_name"]

    parts: list[str] = []

    # 1. Customer-adaptive greeting / empathy opener
    first_name = profile.name.split()[0] if profile.name and profile.name != "Guest Customer" else ""
    if analysis.sentiment.label in {"Urgent", "Negative"}:
        if first_name:
            parts.append(
                f"I'm really sorry about the trouble you're experiencing, {first_name}. Let me help get this sorted out quickly."
            )
        else:
            parts.append(
                "I'm really sorry about the trouble you're experiencing. Let me help get this sorted out quickly."
            )
    elif first_name and analysis.intent == "greeting":
        parts.append(f"Hi {first_name}! Welcome back to {company_name} ({profile.tier} Member).")

    # 2. Live personalized order lookup if available
    if order_info:
        parts.append(f"Here are the latest details I found for your order:\n\n{format_order_markdown(order_info)}")
        if order_info.get("status", "").lower().startswith("delayed"):
            parts.append(
                "Because your shipment has a carrier delay, I can also help escalate this for priority tracking updates if you'd like."
            )
        elif analysis.intent == "order_cancellation":
            if order_info.get("cancellable"):
                parts.append("Good news — this order is still in **Processing**, so it is eligible for immediate cancellation. Click **Create Support Ticket** below to confirm cancellation.")
            else:
                parts.append("Since this order has already moved past processing, it cannot be cancelled automatically. However, you can return it once delivered under our return policy.")

    # 3. Best RAG-retrieved knowledge answer
    if docs_with_scores:
        best_doc, best_score = docs_with_scores[0]
        if best_score >= 0.14 or order_info is None:
            meta = best_doc.metadata
            if meta.get("source_type") == "faq" and meta.get("answer"):
                answer = meta["answer"]
                if not (order_info and analysis.intent == "order_tracking"):
                    parts.append(answer)
            else:
                parts.append(
                    f"Based on **{meta.get('title', 'our knowledge base')}**:\n\n{best_doc.page_content.strip()}"
                )

    # 4. Membership perk tailoring
    if profile.tier in {"Gold", "Platinum"} and analysis.intent in {
        "shipping_delivery",
        "returns_refunds",
        "warranty_repairs",
        "human_agent",
    }:
        perks = {
            "Gold": "As a **Gold member**, you automatically get **free express shipping** and **free 45-day returns**!",
            "Platinum": "As a **Platinum member**, you get **priority 24/7 support**, **free express shipping**, **free 45-day returns**, and a **2-year extended warranty**!",
        }
        parts.append(perks[profile.tier])

    # 5. Fallback if nothing matched strongly
    if not parts:
        parts.append(
            f"I want to make sure you get the most accurate answer from {company_name}. "
            "Could you share a bit more detail (for example, your Order ID like `ORD-1001` or the product name)? "
            "You can also click **Create Support Ticket** to connect with a human specialist."
        )

    # 6. Escalation notice when ML/NLP flags human review
    if analysis.needs_escalation and analysis.intent != "human_agent":
        reason_text = " ".join(analysis.escalation_reasons)
        parts.append(
            f"> **Recommended Next Step:** I've flagged this conversation for optional human review (*{reason_text}*). "
            "Use the **Create Support Ticket** button below for fast follow-up."
        )

    return "\n\n".join(parts)


def convert_history_to_messages(history: list[dict[str, Any]], limit: int = 8) -> list[BaseMessage]:
    """Convert Streamlit chat history dicts into LangChain message objects."""
    messages: list[BaseMessage] = []
    for item in history[-limit:]:
        role = item.get("role")
        content = item.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


class CustomerSupportChatbot:
    """End-to-end AI customer support chatbot built with LangChain + ML + NLP."""

    def __init__(
        self,
        *,
        nlp_engine: NLPEngine,
        retriever: TFIDFKnowledgeRetriever,
        data_service: SupportDataService,
        company_name: str = "NovaShop",
        support_email: str = "support@novashop.example",
    ) -> None:
        self.nlp_engine = nlp_engine
        self.retriever = retriever
        self.data_service = data_service
        self.company_name = company_name
        self.support_email = support_email
        self._local_chain = RunnableLambda(_format_local_rag_response) | StrOutputParser()

    def _build_llm(
        self,
        provider: str,
        *,
        api_key: str = "",
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "llama3.2",
    ) -> Any:
        if provider == PROVIDER_OPENAI:
            if not api_key:
                raise ValueError("OpenAI API key is required for OpenAI mode.")
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model="gpt-4o-mini", temperature=0.2, api_key=api_key)

        if provider == PROVIDER_GEMINI:
            if not api_key:
                raise ValueError("Google API key is required for Google Gemini mode.")
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.2, google_api_key=api_key)

        if provider == PROVIDER_OLLAMA:
            from langchain_community.chat_models import ChatOllama

            return ChatOllama(base_url=ollama_base_url, model=ollama_model, temperature=0.2)

        return None

    def respond(
        self,
        user_message: str,
        *,
        profile: CustomerProfile,
        history: list[dict[str, Any]] | None = None,
        provider: str = PROVIDER_LOCAL,
        api_key: str = "",
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "llama3.2",
    ) -> ChatbotReply:
        """Analyze message, retrieve KB docs, lookup customer order, and generate reply."""
        start = time.perf_counter()

        # 1. Run ML + NLP analysis
        analysis = self.nlp_engine.analyze(user_message)

        # 2. Retrieve relevant knowledge chunks via LangChain BaseRetriever
        docs_with_scores = self.retriever.retrieve_with_scores(
            user_message,
            k=3,
            preferred_intent=analysis.intent if analysis.confidence >= 0.30 else None,
        )

        # 3. Personalized order lookup (from message entity or active customer profile)
        order_info: dict[str, Any] | None = None
        candidate_order_id = ""
        if "order_ids" in analysis.entities:
            candidate_order_id = analysis.entities["order_ids"][0]
        elif profile.order_id and (
            analysis.intent in {"order_tracking", "order_cancellation", "returns_refunds", "warranty_repairs", "payment_billing"}
            or "order" in user_message.lower()
            or "package" in user_message.lower()
            or "delivery" in user_message.lower()
        ):
            candidate_order_id = profile.order_id

        if candidate_order_id:
            order_info = self.data_service.lookup_order(candidate_order_id)

        # 4. Prepare sources metadata
        sources = [
            {
                "title": doc.metadata.get("title", "Knowledge Entry"),
                "source": doc.metadata.get("source", "KB"),
                "intent": doc.metadata.get("intent", "general"),
                "score": round(score, 3),
                "excerpt": doc.page_content[:260],
            }
            for doc, score in docs_with_scores
        ]

        # 5. Execute LangChain chain (External LLM or Smart Local RAG fallback)
        used_fallback = False
        warning = ""
        provider_used = provider

        if provider == PROVIDER_LOCAL:
            reply_text = self._local_chain.invoke(
                {
                    "profile": profile,
                    "analysis": analysis,
                    "docs_with_scores": docs_with_scores,
                    "order_info": order_info,
                    "company_name": self.company_name,
                }
            )
        else:
            try:
                llm = self._build_llm(
                    provider,
                    api_key=api_key,
                    ollama_base_url=ollama_base_url,
                    ollama_model=ollama_model,
                )
                context_text = "\n\n---\n\n".join(
                    f"[{doc.metadata.get('title', 'Doc')}] (relevance: {score:.2f})\n{doc.page_content}"
                    for doc, score in docs_with_scores
                ) or "No specific FAQ entries matched."
                order_context = (
                    f"Active Order Details:\n{format_order_markdown(order_info)}"
                    if order_info
                    else "Active Order Details: None provided."
                )
                system_prompt = build_system_prompt(
                    company_name=self.company_name,
                    support_email=self.support_email,
                    profile=profile,
                    analysis=analysis,
                    context_text=context_text,
                    order_context=order_context,
                )
                prompt_template = ChatPromptTemplate.from_messages(
                    [
                        ("system", "{system_prompt}"),
                        MessagesPlaceholder(variable_name="history"),
                        ("human", "{input}"),
                    ]
                )
                chain = prompt_template | llm | StrOutputParser()
                reply_text = chain.invoke(
                    {
                        "system_prompt": system_prompt,
                        "history": convert_history_to_messages(history or []),
                        "input": user_message,
                    }
                )
            except Exception as exc:
                used_fallback = True
                warning = f"{provider} unavailable ({exc}). Responded using Smart Local ML + NLP + RAG mode."
                provider_used = f"{PROVIDER_LOCAL} (Fallback)"
                reply_text = self._local_chain.invoke(
                    {
                        "profile": profile,
                        "analysis": analysis,
                        "docs_with_scores": docs_with_scores,
                        "order_info": order_info,
                        "company_name": self.company_name,
                    }
                )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        suggestions = INTENT_FOLLOWUPS.get(analysis.intent, INTENT_FOLLOWUPS["greeting"])

        return ChatbotReply(
            text=reply_text,
            analysis=analysis,
            sources=sources,
            order_info=order_info,
            response_ms=round(elapsed_ms, 1),
            provider_used=provider_used,
            suggestions=suggestions,
            used_fallback=used_fallback,
            warning=warning,
        )
