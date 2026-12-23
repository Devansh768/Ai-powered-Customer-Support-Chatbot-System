"""Unit and integration tests for the AI-powered customer support chatbot."""

from __future__ import annotations

from pathlib import Path

from src.chatbot_chain import CustomerProfile, CustomerSupportChatbot
from src.config import PROVIDER_LOCAL
from src.nlp_engine import NLPEngine, analyze_sentiment, extract_entities
from src.order_service import SupportDataService
from src.rag_retriever import create_retriever, load_knowledge_base, parse_uploaded_file


def _build_stack(tmp_path: Path):
    kb = load_knowledge_base()
    nlp = NLPEngine(kb)
    retriever = create_retriever(kb, k=3)
    data_service = SupportDataService(db_path=tmp_path / "test_support.db")
    chatbot = CustomerSupportChatbot(
        nlp_engine=nlp,
        retriever=retriever,
        data_service=data_service,
        company_name="NovaShop",
    )
    return kb, nlp, retriever, data_service, chatbot


def test_nlp_sentiment_and_entities() -> None:
    pos = analyze_sentiment("Thank you so much, awesome and fast support!")
    assert pos.label == "Positive"
    assert pos.score > 0.2

    neg = analyze_sentiment("This is unacceptable! I was charged twice, get me a manager!")
    assert neg.label in {"Urgent", "Negative"}
    assert neg.urgency == "High"

    entities = extract_entities("Check order ord-1001 for user@example.com about $49.99")
    assert entities["order_ids"] == ["ORD-1001"]
    assert entities["emails"] == ["user@example.com"]
    assert entities["amounts"] == ["$49.99"]


def test_ml_intent_classifier_and_rag(tmp_path: Path) -> None:
    kb, nlp, retriever, _, _ = _build_stack(tmp_path)
    assert len(kb) >= 10
    assert nlp.classifier.metrics["accuracy"] > 0.65

    res = nlp.analyze("Where is my package ORD-1001?")
    assert res.intent == "order_tracking"
    assert "ORD-1001" in res.entities["order_ids"]

    docs = retriever.retrieve_with_scores("return policy refund", k=2, preferred_intent="returns_refunds")
    assert len(docs) == 2
    assert docs[0][0].metadata["intent"] == "returns_refunds"


def test_custom_document_upload_parsing() -> None:
    content = b"Our weekend pickup window is 9 AM to 5 PM at our downtown warehouse."
    docs = parse_uploaded_file("pickup_policy.txt", content)
    assert len(docs) == 1
    assert "weekend pickup" in docs[0].page_content.lower()


def test_chatbot_personalization_and_tickets(tmp_path: Path) -> None:
    _, _, _, data_service, chatbot = _build_stack(tmp_path)

    # Order lookup personalized to customer message
    reply = chatbot.respond(
        "Where is my order ORD-1001?",
        profile=CustomerProfile(name="Aarav Sharma", tier="Gold", order_id="ORD-1001"),
        provider=PROVIDER_LOCAL,
    )
    assert reply.order_info is not None
    assert reply.order_info["order_id"] == "ORD-1001"
    assert "ExpressLine" in reply.text
    assert reply.response_ms >= 0

    # Escalation trigger on human agent request
    esc_reply = chatbot.respond(
        "I want to speak to a human manager right now!",
        profile=CustomerProfile(name="Sofia Garcia", tier="Gold", order_id="ORD-1004"),
        provider=PROVIDER_LOCAL,
    )
    assert esc_reply.analysis.needs_escalation is True

    # Log interaction, CSAT, and ticket persistence
    iid = data_service.log_interaction(
        session_id="s1",
        customer_name="Aarav Sharma",
        customer_tier="Gold",
        user_message="Where is my order ORD-1001?",
        bot_response=reply.text,
        intent=reply.analysis.intent,
        confidence=reply.analysis.confidence,
        sentiment_label=reply.analysis.sentiment.label,
        sentiment_score=reply.analysis.sentiment.score,
        urgency=reply.analysis.sentiment.urgency,
        escalated=reply.analysis.needs_escalation,
        response_ms=reply.response_ms,
        provider=reply.provider_used,
    )
    data_service.save_csat(iid, 5)
    tid = data_service.create_ticket(
        customer_name="Sofia Garcia",
        customer_tier="Gold",
        order_id="ORD-1004",
        intent="human_agent",
        priority="High",
        subject="Manager escalation",
        summary="Delayed order escalation",
    )
    data_service.update_ticket_status(tid, "Resolved")

    summary = data_service.get_summary_metrics()
    assert summary["total_queries"] == 1
    assert summary["auto_resolution_rate"] == 100.0
    assert summary["avg_csat"] == 5.0
    assert summary["ticket_count"] == 1
    assert data_service.list_tickets()[0]["status"] == "Resolved"
