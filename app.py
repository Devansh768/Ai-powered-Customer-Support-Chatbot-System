"""AI-Powered Customer Support Chatbot — Streamlit Application.

Stack: Python | scikit-learn (ML) | NLP | LangChain | LLMs | Streamlit | SQLite
Benefits: 24/7 Support • Fast Response • Less Manual Work • Better Customer Experience
"""

from __future__ import annotations

import uuid
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.chatbot_chain import CustomerProfile, CustomerSupportChatbot
from src.config import (
    AVAILABLE_PROVIDERS,
    PROVIDER_GEMINI,
    PROVIDER_LOCAL,
    PROVIDER_OLLAMA,
    PROVIDER_OPENAI,
    get_config,
)
from src.nlp_engine import NLPEngine
from src.order_service import SupportDataService
from src.rag_retriever import (
    create_retriever,
    load_knowledge_base,
    parse_uploaded_file,
    save_knowledge_base,
)

st.set_page_config(
    page_title="AI Customer Support Chatbot",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(120deg, #1E3A8A 0%, #2563EB 55%, #0EA5E9 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.16);
    }
    .hero-banner h2 { margin: 0 0 0.25rem 0; font-size: 1.45rem; font-weight: 700; color: #FFFFFF; }
    .hero-banner p { margin: 0; font-size: 0.92rem; opacity: 0.92; }
    .benefit-row {
        display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.8rem;
    }
    .benefit-pill {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #FFFFFF;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .kpi-title { font-size: 0.78rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi-value { font-size: 1.65rem; font-weight: 700; color: #0F172A; margin: 0.2rem 0; }
    .kpi-sub { font-size: 0.8rem; color: #475569; }
    .meta-strip {
        display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.4rem; margin-bottom: 0.35rem;
    }
    .badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        border: 1px solid transparent;
    }
    .badge-blue { background: #EFF6FF; color: #1D4ED8; border-color: #BFDBFE; }
    .badge-green { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
    .badge-amber { background: #FFFBEB; color: #B45309; border-color: #FDE68A; }
    .badge-red { background: #FEF2F2; color: #B91C1C; border-color: #FECACA; }
    .badge-slate { background: #F1F5F9; color: #334155; border-color: #CBD5E1; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def init_state() -> None:
    """Initialize persistent session state objects."""
    cfg = get_config()
    if "config" not in st.session_state:
        st.session_state.config = cfg
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex[:10]
    if "kb_entries" not in st.session_state:
        st.session_state.kb_entries = load_knowledge_base()
    if "extra_docs" not in st.session_state:
        st.session_state.extra_docs = []
    if "uploaded_file_names" not in st.session_state:
        st.session_state.uploaded_file_names = []
    if "data_service" not in st.session_state:
        st.session_state.data_service = SupportDataService()
    if "nlp_engine" not in st.session_state:
        st.session_state.nlp_engine = NLPEngine(
            st.session_state.kb_entries,
            confidence_threshold=cfg.escalation_confidence_threshold,
            sentiment_threshold=cfg.escalation_sentiment_threshold,
        )
    if "retriever" not in st.session_state:
        st.session_state.retriever = create_retriever(
            st.session_state.kb_entries,
            st.session_state.extra_docs,
            k=3,
        )
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "feedback_given" not in st.session_state:
        st.session_state.feedback_given = {}
    if "created_tickets_for_msg" not in st.session_state:
        st.session_state.created_tickets_for_msg = {}


def rebuild_ai_pipeline() -> dict[str, Any]:
    """Retrain ML intent classifier and rebuild LangChain TF-IDF RAG index."""
    metrics = st.session_state.nlp_engine.retrain(st.session_state.kb_entries)
    st.session_state.retriever = create_retriever(
        st.session_state.kb_entries,
        st.session_state.extra_docs,
        k=3,
    )
    return metrics


def sentiment_badge_class(label: str) -> str:
    return {
        "Positive": "badge-green",
        "Neutral": "badge-slate",
        "Negative": "badge-amber",
        "Urgent": "badge-red",
    }.get(label, "badge-slate")


def process_user_message(
    user_text: str,
    *,
    chatbot: CustomerSupportChatbot,
    profile: CustomerProfile,
    provider: str,
    api_key: str,
    ollama_url: str,
    ollama_model: str,
) -> None:
    """Run chatbot pipeline, persist interaction, and append chat messages."""
    history_snapshot = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": user_text})

    reply = chatbot.respond(
        user_text,
        profile=profile,
        history=history_snapshot,
        provider=provider,
        api_key=api_key,
        ollama_base_url=ollama_url,
        ollama_model=ollama_model,
    )

    interaction_id = st.session_state.data_service.log_interaction(
        session_id=st.session_state.session_id,
        customer_name=profile.name,
        customer_tier=profile.tier,
        user_message=user_text,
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

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply.text,
            "interaction_id": interaction_id,
            "analysis": reply.analysis.to_dict(),
            "sources": reply.sources,
            "order_info": reply.order_info,
            "response_ms": reply.response_ms,
            "provider_used": reply.provider_used,
            "suggestions": reply.suggestions,
            "warning": reply.warning,
            "user_query": user_text,
            "customer_name": profile.name,
            "customer_tier": profile.tier,
        }
    )


def seed_sample_analytics(data_service: SupportDataService) -> None:
    """Insert a small realistic set of sample interactions for dashboard demos."""
    samples = [
        ("Aarav Sharma", "Gold", "Where is order ORD-1001?", "order_tracking", 0.91, "Neutral", 0.0, "Low", False, 14.2, 5),
        ("Maya Patel", "Platinum", "How do I return my keyboard?", "returns_refunds", 0.87, "Neutral", -0.1, "Low", False, 16.5, 5),
        ("Liam Chen", "Standard", "Cancel my order ORD-1003", "order_cancellation", 0.83, "Negative", -0.35, "Medium", False, 18.0, 4),
        ("Sofia Garcia", "Gold", "My package is delayed and unacceptable! I want a manager!", "human_agent", 0.89, "Urgent", -0.85, "High", True, 21.4, 3),
        ("Guest Customer", "Standard", "Do you have any promo codes?", "promotions_discounts", 0.94, "Positive", 0.4, "Low", False, 11.8, 5),
        ("Noah Brooks", "Standard", "Thank you so much, fast help!", "gratitude_goodbye", 0.96, "Positive", 0.9, "Low", False, 9.5, 5),
        ("Guest Customer", "Standard", "My credit card was declined twice", "payment_billing", 0.88, "Negative", -0.5, "Medium", False, 15.1, 4),
        ("Guest Customer", "Standard", "I forgot my password", "account_access", 0.92, "Neutral", -0.05, "Low", False, 12.3, 5),
    ]
    for name, tier, msg, intent, conf, s_lbl, s_score, urg, esc, ms, csat in samples:
        iid = data_service.log_interaction(
            session_id="demo-seed",
            customer_name=name,
            customer_tier=tier,
            user_message=msg,
            bot_response="Automated demo response generated by AI Customer Support Assistant.",
            intent=intent,
            confidence=conf,
            sentiment_label=s_lbl,
            sentiment_score=s_score,
            urgency=urg,
            escalated=esc,
            response_ms=ms,
            provider=PROVIDER_LOCAL,
        )
        data_service.save_csat(iid, csat)


def render_sidebar() -> tuple[str, str, CustomerProfile, str, str, str, str]:
    """Render sidebar settings and return active configuration."""
    cfg = st.session_state.config
    data_service: SupportDataService = st.session_state.data_service

    with st.sidebar:
        st.markdown("## 🤖 Support Console")
        company_name = st.text_input("Brand / Company Name", value=cfg.company_name)
        support_email = st.text_input("Support Email", value=cfg.support_email)

        st.divider()
        st.markdown("### 👤 Customer Context")
        st.caption("Responses automatically adapt to the active customer profile and order.")

        orders = data_service.list_orders()
        preset_labels = ["Guest Customer (Custom)"] + [
            f"{o['customer_name']} ({o['tier']} • {o['order_id']})" for o in orders
        ]
        selected_preset = st.selectbox("Select Customer Profile", preset_labels, index=0)

        if selected_preset == "Guest Customer (Custom)":
            cust_name = st.text_input("Customer Name", value="Guest Customer")
            cust_tier = st.selectbox("Membership Tier", ["Standard", "Gold", "Platinum"], index=0)
            cust_order_id = st.text_input("Active Order ID (optional)", placeholder="e.g., ORD-1001")
        else:
            idx = preset_labels.index(selected_preset) - 1
            chosen = orders[idx]
            cust_name = chosen["customer_name"]
            cust_tier = chosen["tier"]
            cust_order_id = chosen["order_id"]
            st.info(f"**Tier:** {cust_tier}  \n**Order:** `{cust_order_id}` — {chosen['status']}")

        profile = CustomerProfile(name=cust_name, tier=cust_tier, order_id=cust_order_id.strip().upper())

        st.divider()
        st.markdown("### 🧠 AI Engine (LangChain)")
        provider = st.selectbox("Model Provider", AVAILABLE_PROVIDERS, index=0)

        api_key = ""
        ollama_url = cfg.ollama_base_url
        ollama_model = cfg.ollama_model

        if provider == PROVIDER_OPENAI:
            api_key = st.text_input("OpenAI API Key", value=cfg.openai_api_key, type="password")
            st.caption("Uses `gpt-4o-mini` via `langchain-openai`. Falls back safely if unavailable.")
        elif provider == PROVIDER_GEMINI:
            api_key = st.text_input("Google Gemini API Key", value=cfg.google_api_key, type="password")
            st.caption("Uses `gemini-2.0-flash` via `langchain-google-genai`. Falls back safely if unavailable.")
        elif provider == PROVIDER_OLLAMA:
            ollama_url = st.text_input("Ollama Base URL", value=cfg.ollama_base_url)
            ollama_model = st.text_input("Ollama Model", value=cfg.ollama_model)
            st.caption("Connects to your local Ollama server via LangChain.")
        else:
            st.success("Ready out-of-the-box — zero API key required!")

        with st.expander("📦 Sample Order IDs for Testing"):
            for o in orders:
                st.markdown(f"- **`{o['order_id']}`** — {o['customer_name']} (*{o['status']}*)")

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🗑️ Clear Chat", width="stretch"):
                st.session_state.messages = []
                st.session_state.session_id = uuid.uuid4().hex[:10]
                st.rerun()
        with col_b:
            metrics = st.session_state.nlp_engine.classifier.metrics
            st.metric("ML Acc.", f"{metrics.get('accuracy', 0) * 100:.0f}%")

    return company_name, support_email, profile, provider, api_key, ollama_url, ollama_model


def render_chat_tab(
    chatbot: CustomerSupportChatbot,
    company_name: str,
    profile: CustomerProfile,
    provider: str,
    api_key: str,
    ollama_url: str,
    ollama_model: str,
) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <h2>{company_name} — AI-Powered Customer Support Chatbot</h2>
            <p>Personalized, automatic customer assistance powered by Python, Machine Learning, NLP, LangChain &amp; LLMs.</p>
            <div class="benefit-row">
                <span class="benefit-pill">🕒 24/7 Customer Support</span>
                <span class="benefit-pill">⚡ Fast Response</span>
                <span class="benefit-pill">🤖 Less Manual Work</span>
                <span class="benefit-pill">⭐ Better Customer Experience</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Starter prompt chips when chat is empty
    if not st.session_state.messages:
        st.markdown("**Try asking a question:**")
        starters = [
            "Where is my order ORD-1001?",
            "How do I return an item and get a refund?",
            "My card was declined twice — help!",
            "What are your shipping options?",
            "Do you have any promo codes?",
            "I want to speak to a human agent",
        ]
        cols = st.columns(3)
        for idx, starter in enumerate(starters):
            if cols[idx % 3].button(starter, key=f"starter_{idx}", width="stretch"):
                st.session_state.pending_prompt = starter
                st.rerun()

    # Render conversation history
    data_service: SupportDataService = st.session_state.data_service
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] == "assistant" and "analysis" in msg:
                analysis = msg["analysis"]
                if msg.get("warning"):
                    st.warning(msg["warning"])

                intent_lbl = analysis["intent"].replace("_", " ").title()
                conf_pct = analysis["confidence"] * 100
                sent_lbl = analysis["sentiment_label"]
                sent_cls = sentiment_badge_class(sent_lbl)
                status_badge = (
                    '<span class="badge badge-red">Escalation Recommended</span>'
                    if analysis["needs_escalation"]
                    else '<span class="badge badge-green">Auto-Resolved</span>'
                )
                st.markdown(
                    f"""
                    <div class="meta-strip">
                        <span class="badge badge-blue">Intent: {intent_lbl} ({conf_pct:.0f}%)</span>
                        <span class="badge {sent_cls}">Sentiment: {sent_lbl}</span>
                        <span class="badge badge-slate">⚡ {msg['response_ms']:.1f} ms</span>
                        {status_badge}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                action_cols = st.columns([0.14, 0.14, 0.28, 0.44])
                iid = msg.get("interaction_id")
                given = st.session_state.feedback_given.get(i)

                with action_cols[0]:
                    if st.button("👍 Helpful", key=f"up_{i}", disabled=given is not None, width="stretch"):
                        if iid is not None:
                            data_service.save_csat(iid, 5)
                        st.session_state.feedback_given[i] = 5
                        st.toast("Thanks for your feedback!", icon="✅")
                        st.rerun()
                with action_cols[1]:
                    if st.button("👎 Needs Work", key=f"down_{i}", disabled=given is not None, width="stretch"):
                        if iid is not None:
                            data_service.save_csat(iid, 2)
                        st.session_state.feedback_given[i] = 2
                        st.toast("Feedback recorded so we can improve.", icon="📝")
                        st.rerun()
                with action_cols[2]:
                    existing_ticket = st.session_state.created_tickets_for_msg.get(i)
                    if existing_ticket:
                        st.success(f"Ticket `{existing_ticket}` created")
                    else:
                        btn_type = "primary" if analysis["needs_escalation"] else "secondary"
                        if st.button("🎫 Create Support Ticket", key=f"tkt_{i}", type=btn_type, width="stretch"):
                            order_id = msg["order_info"]["order_id"] if msg.get("order_info") else ""
                            priority = "High" if analysis["urgency"] == "High" else "Medium"
                            reasons = ", ".join(analysis.get("escalation_reasons", []))
                            summary_body = (
                                f"Query: {msg.get('user_query', '')}\nReasons: {reasons}"
                                if reasons
                                else f"Customer requested ticket for: {msg.get('user_query', '')}"
                            )
                            tid = data_service.create_ticket(
                                customer_name=msg.get("customer_name", profile.name),
                                customer_tier=msg.get("customer_tier", profile.tier),
                                order_id=order_id,
                                intent=analysis["intent"],
                                priority=priority,
                                subject=f"{intent_lbl} — {msg.get('customer_name', 'Customer')}",
                                summary=summary_body,
                            )
                            st.session_state.created_tickets_for_msg[i] = tid
                            st.rerun()

                with st.expander("🔍 Inspect NLP, ML & LangChain RAG Pipeline"):
                    d_col1, d_col2 = st.columns(2)
                    with d_col1:
                        st.markdown("**Top ML Intent Probabilities**")
                        for intent_name, prob in analysis["top_intents"]:
                            st.progress(min(max(prob, 0.0), 1.0), text=f"{intent_name}: {prob:.1%}")
                        st.markdown(f"**Urgency:** `{analysis['urgency']}` | **Polarity:** `{analysis['sentiment_score']}`")
                        if analysis["entities"]:
                            st.markdown("**Extracted Entities:**")
                            st.json(analysis["entities"])
                        else:
                            st.caption("No structured entities (order ID, email, etc.) detected.")
                        if analysis["escalation_reasons"]:
                            st.markdown("**Escalation Triggers:**")
                            for r in analysis["escalation_reasons"]:
                                st.write(f"- {r}")
                    with d_col2:
                        st.markdown("**Retrieved Knowledge Sources (LangChain RAG)**")
                        for src in msg.get("sources", []):
                            st.markdown(
                                f"- **{src['title']}** (`{src['source']}` • score: `{src['score']}`)"
                            )
                        if msg.get("order_info"):
                            st.markdown("**Matched CRM Order:**")
                            st.json(msg["order_info"])
                        st.caption(f"Engine: {msg.get('provider_used', PROVIDER_LOCAL)}")

    # Contextual follow-up chips under the latest assistant reply
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        suggestions = st.session_state.messages[-1].get("suggestions", [])
        if suggestions:
            st.caption("Suggested follow-ups:")
            f_cols = st.columns(len(suggestions))
            for idx, sug in enumerate(suggestions):
                if f_cols[idx].button(sug, key=f"followup_{len(st.session_state.messages)}_{idx}", width="stretch"):
                    st.session_state.pending_prompt = sug
                    st.rerun()

    # Chat input or queued button prompt
    typed_prompt = st.chat_input(f"Ask {company_name} support anything (available 24/7)...")
    active_prompt = st.session_state.pending_prompt or typed_prompt
    if active_prompt:
        st.session_state.pending_prompt = None
        process_user_message(
            active_prompt,
            chatbot=chatbot,
            profile=profile,
            provider=provider,
            api_key=api_key,
            ollama_url=ollama_url,
            ollama_model=ollama_model,
        )
        st.rerun()


def render_kb_tab() -> None:
    st.subheader("📚 Knowledge Base & Live ML Training")
    st.write("Upload custom business documents or add FAQs—the LangChain RAG retriever and scikit-learn intent classifier retrain automatically.")

    metrics = st.session_state.nlp_engine.classifier.metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cross-Val Accuracy", f"{metrics.get('accuracy', 0) * 100:.1f}%")
    m2.metric("Macro F1 Score", f"{metrics.get('macro_f1', 0):.3f}")
    m3.metric("Training Utterances", metrics.get("samples", 0))
    m4.metric("Intent Classes", metrics.get("intents", 0))
    if metrics.get("backend"):
        st.caption(f"Active ML Classifier Engine: `{metrics['backend']}`")

    st.divider()
    col_upload, col_faq = st.columns(2)

    with col_upload:
        st.markdown("### 📄 Upload Company Documents (RAG)")
        uploaded_files = st.file_uploader(
            "Upload `.txt`, `.md`, `.csv`, or `.pdf` files",
            type=["txt", "md", "csv", "pdf"],
            accept_multiple_files=True,
        )
        if st.button("Index Uploaded Documents", type="primary", disabled=not uploaded_files):
            added_chunks = 0
            for uf in uploaded_files or []:
                try:
                    docs = parse_uploaded_file(uf.name, uf.read())
                    st.session_state.extra_docs.extend(docs)
                    if uf.name not in st.session_state.uploaded_file_names:
                        st.session_state.uploaded_file_names.append(uf.name)
                    added_chunks += len(docs)
                except Exception as exc:
                    st.error(f"Could not process `{uf.name}`: {exc}")
            if added_chunks > 0:
                rebuild_ai_pipeline()
                st.success(f"Indexed {added_chunks} document chunks into LangChain RAG!")
                st.rerun()

        if st.session_state.uploaded_file_names:
            st.markdown("**Indexed Custom Files:**")
            for fname in st.session_state.uploaded_file_names:
                st.write(f"- `{fname}`")
            if st.button("Clear Uploaded Docs"):
                st.session_state.extra_docs = []
                st.session_state.uploaded_file_names = []
                rebuild_ai_pipeline()
                st.rerun()

    with col_faq:
        st.markdown("### ➕ Add New FAQ & Train Intent")
        with st.form("add_faq_form", clear_on_submit=True):
            faq_title = st.text_input("Title", placeholder="e.g., International Customs Policy")
            faq_intent = st.text_input("Intent Label (snake_case)", placeholder="e.g., customs_duties")
            faq_question = st.text_input("Canonical Question", placeholder="Who pays customs fees?")
            faq_answer = st.text_area("Official Support Answer")
            faq_tags = st.text_input("Keywords / Tags (comma-separated)", placeholder="customs, duties, tax")
            faq_examples = st.text_area(
                "Training Examples (one per line)",
                placeholder="Do I pay import tax?\nAre customs duties included?\nInternational tax fees",
            )
            submitted = st.form_submit_button("Save FAQ & Retrain ML Model", type="primary")
            if submitted:
                if not faq_title or not faq_intent or not faq_answer:
                    st.error("Please provide at least a Title, Intent Label, and Answer.")
                else:
                    clean_intent = faq_intent.strip().lower().replace(" ", "_")
                    new_entry = {
                        "id": f"faq-custom-{uuid.uuid4().hex[:6]}",
                        "intent": clean_intent,
                        "title": faq_title.strip(),
                        "question": faq_question.strip() or faq_title.strip(),
                        "answer": faq_answer.strip(),
                        "tags": [t.strip() for t in faq_tags.split(",") if t.strip()],
                        "examples": [line.strip() for line in faq_examples.splitlines() if line.strip()],
                    }
                    st.session_state.kb_entries.append(new_entry)
                    save_knowledge_base(st.session_state.kb_entries)
                    rebuild_ai_pipeline()
                    st.success(f"Added `{new_entry['title']}` and retrained the ML intent classifier!")
                    st.rerun()

    st.divider()
    st.markdown(f"### 📖 Active FAQ Entries ({len(st.session_state.kb_entries)})")
    for entry in st.session_state.kb_entries:
        with st.expander(f"**{entry['title']}** — intent: `{entry['intent']}` ({len(entry.get('examples', []))} examples)"):
            st.markdown(f"**Q:** {entry['question']}")
            st.markdown(f"**A:** {entry['answer']}")
            if entry.get("tags"):
                st.caption("Tags: " + ", ".join(entry["tags"]))


def render_analytics_tab() -> None:
    st.subheader("📊 Analytics & Core Business Benefits")
    data_service: SupportDataService = st.session_state.data_service
    summary = data_service.get_summary_metrics()
    interactions = data_service.list_interactions()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">🕒 24/7 Availability</div>
                <div class="kpi-value">100%</div>
                <div class="kpi-sub">{summary['total_queries']} total queries handled anytime</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        avg_ms_text = f"{summary['avg_response_ms']:.0f} ms" if summary["total_queries"] else "—"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">⚡ Fast Response Time</div>
                <div class="kpi-value">{avg_ms_text}</div>
                <div class="kpi-sub">Instant AI reply vs. minutes in queue</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">🤖 Less Manual Work</div>
                <div class="kpi-value">{summary['auto_resolution_rate']:.1f}%</div>
                <div class="kpi-sub">~{summary['estimated_minutes_saved']:.0f} agent min saved • {summary['ticket_count']} tickets</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        csat_text = f"{summary['avg_csat']:.1f} / 5" if summary["rated_count"] else "—"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">⭐ Customer Experience</div>
                <div class="kpi-value">{csat_text}</div>
                <div class="kpi-sub">Avg sentiment: {summary['avg_sentiment']:+.2f} ({summary['rated_count']} ratings)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    if not interactions:
        st.info("No chat interactions logged yet. Send a few messages in **Live Support Chat**—or click below to load sample analytics data.")
        if st.button("Load Sample Analytics Demo Data"):
            seed_sample_analytics(data_service)
            st.rerun()
        return

    df = pd.DataFrame(interactions)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["resolution"] = df["escalated"].map({0: "Auto-Resolved", 1: "Escalated"})

    c1, c2 = st.columns(2)
    with c1:
        intent_counts = df["intent"].value_counts().reset_index()
        intent_counts.columns = ["Intent", "Count"]
        fig_intent = px.bar(
            intent_counts,
            x="Count",
            y="Intent",
            orientation="h",
            title="Detected Customer Intents",
            color="Count",
            color_continuous_scale="Blues",
        )
        fig_intent.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        st.plotly_chart(fig_intent, width="stretch")

    with c2:
        sent_counts = df["sentiment_label"].value_counts().reset_index()
        sent_counts.columns = ["Sentiment", "Count"]
        fig_sent = px.pie(
            sent_counts,
            names="Sentiment",
            values="Count",
            hole=0.52,
            title="Customer Sentiment Breakdown",
            color="Sentiment",
            color_discrete_map={
                "Positive": "#10B981",
                "Neutral": "#64748B",
                "Negative": "#F59E0B",
                "Urgent": "#EF4444",
            },
        )
        fig_sent.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_sent, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        res_counts = df["resolution"].value_counts().reset_index()
        res_counts.columns = ["Outcome", "Count"]
        fig_res = px.bar(
            res_counts,
            x="Outcome",
            y="Count",
            title="Automation vs. Human Escalation",
            color="Outcome",
            color_discrete_map={"Auto-Resolved": "#2563EB", "Escalated": "#F97316"},
        )
        fig_res.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        st.plotly_chart(fig_res, width="stretch")

    with c4:
        trend_df = df.sort_values("id")
        fig_lat = px.line(
            trend_df,
            x="id",
            y="response_ms",
            markers=True,
            title="Response Latency Trend (ms)",
            labels={"id": "Interaction #", "response_ms": "Latency (ms)"},
        )
        fig_lat.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_lat, width="stretch")

    st.markdown("### 🧾 Recent Interactions")
    display_cols = [
        "id", "customer_name", "customer_tier", "user_message",
        "intent", "confidence", "sentiment_label", "resolution", "response_ms", "csat_rating",
    ]
    st.dataframe(df[display_cols].head(25), width="stretch", hide_index=True)


def render_tickets_tab(profile: CustomerProfile) -> None:
    st.subheader("🎫 Support Tickets & Escalation Queue")
    st.caption("Escalated conversations are automatically packaged with customer context and intent so human agents spend less time repeating questions.")

    data_service: SupportDataService = st.session_state.data_service

    with st.expander("➕ Manually Create Support Ticket"):
        with st.form("manual_ticket_form", clear_on_submit=True):
            t_col1, t_col2 = st.columns(2)
            with t_col1:
                t_name = st.text_input("Customer Name", value=profile.name)
                t_order = st.text_input("Order ID (optional)", value=profile.order_id)
            with t_col2:
                t_tier = st.selectbox("Tier", ["Standard", "Gold", "Platinum"], index=["Standard", "Gold", "Platinum"].index(profile.tier))
                t_priority = st.selectbox("Priority", ["Low", "Medium", "High"], index=1)
            t_subject = st.text_input("Subject", placeholder="e.g., Delayed delivery follow-up")
            t_summary = st.text_area("Summary")
            if st.form_submit_button("Create Ticket", type="primary"):
                if t_subject and t_summary:
                    tid = data_service.create_ticket(
                        customer_name=t_name,
                        customer_tier=t_tier,
                        order_id=t_order,
                        intent="manual_ticket",
                        priority=t_priority,
                        subject=t_subject,
                        summary=t_summary,
                    )
                    st.success(f"Created ticket `{tid}`!")
                    st.rerun()
                else:
                    st.error("Subject and Summary are required.")

    tickets = data_service.list_tickets()
    if not tickets:
        st.info("No support tickets yet. Escalated queries from **Live Support Chat** will appear here.")
        return

    for tkt in tickets:
        with st.container(border=True):
            hc1, hc2, hc3 = st.columns([0.55, 0.25, 0.20])
            with hc1:
                st.markdown(f"**`{tkt['ticket_id']}` — {tkt['subject']}**")
                st.caption(
                    f"Customer: {tkt['customer_name']} ({tkt['customer_tier']}) • "
                    f"Order: `{tkt['order_id'] or 'N/A'}` • Created: {tkt['created_at']}"
                )
                st.write(tkt["summary"])
            with hc2:
                st.markdown(f"**Priority:** `{tkt['priority']}`")
                st.markdown(f"**Intent:** `{tkt['intent']}`")
            with hc3:
                statuses = ["Open", "In Progress", "Resolved"]
                curr_idx = statuses.index(tkt["status"]) if tkt["status"] in statuses else 0
                new_status = st.selectbox(
                    "Status",
                    statuses,
                    index=curr_idx,
                    key=f"status_{tkt['ticket_id']}",
                )
                if new_status != tkt["status"]:
                    data_service.update_ticket_status(tkt["ticket_id"], new_status)
                    st.toast(f"Updated {tkt['ticket_id']} → {new_status}", icon="✅")
                    st.rerun()


def main() -> None:
    init_state()
    company_name, support_email, profile, provider, api_key, ollama_url, ollama_model = render_sidebar()

    chatbot = CustomerSupportChatbot(
        nlp_engine=st.session_state.nlp_engine,
        retriever=st.session_state.retriever,
        data_service=st.session_state.data_service,
        company_name=company_name,
        support_email=support_email,
    )

    tab_chat, tab_kb, tab_analytics, tab_tickets = st.tabs(
        [
            "💬 Live Support Chat",
            "📚 Knowledge Base & ML",
            "📊 Analytics & Benefits",
            "🎫 Support Tickets",
        ]
    )

    with tab_chat:
        render_chat_tab(chatbot, company_name, profile, provider, api_key, ollama_url, ollama_model)
    with tab_kb:
        render_kb_tab()
    with tab_analytics:
        render_analytics_tab()
    with tab_tickets:
        render_tickets_tab(profile)


if __name__ == "__main__":
    main()
