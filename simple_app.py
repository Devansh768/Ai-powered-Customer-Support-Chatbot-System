"""Compact AI-Powered Customer Support Chatbot (Single-File Edition)."""

import json, math, re, time
from collections import Counter
from pathlib import Path
import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

DATA = Path(__file__).parent / "data"
KB = json.loads((DATA / "knowledge_base.json").read_text(encoding="utf-8"))
ORDERS = json.loads((DATA / "sample_orders.json").read_text(encoding="utf-8"))

POS_WORDS = {"thanks", "thank", "great", "good", "awesome", "love", "fast", "happy", "solved", "helpful"}
NEG_WORDS = {"bad", "worst", "late", "delayed", "broken", "wrong", "declined", "twice", "angry", "refund", "cancel", "issue", "error"}


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1]


def analyze_nlp(text: str) -> tuple[str, str, str]:
    words = set(tokenize(text))
    score = len(words & POS_WORDS) - len(words & NEG_WORDS)
    sentiment = "Positive" if score > 0 else ("Negative" if score < 0 else "Neutral")
    match = re.search(r"\bORD-\d{3,6}\b", text.upper())
    order_id = match.group(0) if match else ""
    escalate = any(k in text.lower() for k in ("human", "agent", "manager", "urgent")) or score <= -2
    return sentiment, order_id, ("Escalate" if escalate else "Auto-Resolved")


def tfidf_match(query: str) -> tuple[dict, float]:
    docs = [f"{e['title']} {e['question']} {' '.join(e['tags'])} {' '.join(e['examples'])}" for e in KB]
    all_toks = [tokenize(d) for d in docs]
    idf = {t: math.log((len(docs) + 1) / (sum(t in d for d in all_toks) + 1)) + 1 for t in set().union(*all_toks)}

    def vec(toks: list[str]) -> dict[str, float]:
        v = {t: (1 + math.log(c)) * idf[t] for t, c in Counter(toks).items() if t in idf}
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / n for t, x in v.items()}

    qv = vec(tokenize(query))
    scores = [sum(val * vec(dt).get(t, 0.0) for t, val in qv.items()) for dt in all_toks]
    best = max(range(len(scores)), key=lambda i: scores[i])
    return KB[best], round(scores[best], 2)


def local_reply(data: dict) -> str:
    opener = f"I'm sorry for the inconvenience, {data['name']}. " if data["sentiment"] == "Negative" else ""
    order_note = ""
    if data["order"]:
        o = data["order"]
        order_note = f"\n\n**Order `{o['order_id']}` ({o['item']}):** {o['status']} via {o['carrier']} (ETA: {o['estimated_delivery']})."
    perk = f"\n\n*{data['tier']} perk: free express shipping & 45-day returns.*" if data["tier"] in {"Gold", "Platinum"} else ""
    esc = "\n\n> Flagged for a human specialist if you need further help." if data["status"] == "Escalate" else ""
    return f"{opener}{data['answer']}{order_note}{perk}{esc}"


def generate_answer(query: str, name: str, tier: str, default_order: str, api_key: str) -> dict:
    start = time.perf_counter()
    sentiment, found_order, status = analyze_nlp(query)
    entry, score = tfidf_match(query)
    order = ORDERS.get(found_order or default_order.upper())
    payload = {"name": name, "tier": tier, "sentiment": sentiment, "status": status, "answer": entry["answer"], "order": order, "query": query}

    if api_key.strip():
        try:
            from langchain_openai import ChatOpenAI
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful 24/7 customer support bot. Customer: {name} ({tier}). Sentiment: {sentiment}. "
                           "FAQ: {answer}. Order: {order}. Respond concisely and empathetically."),
                ("human", "{query}"),
            ])
            text = (prompt | ChatOpenAI(model="gpt-4o-mini", temperature=0.2, api_key=api_key) | StrOutputParser()).invoke(payload)
        except Exception:
            text = (RunnableLambda(local_reply) | StrOutputParser()).invoke(payload)
    else:
        text = (RunnableLambda(local_reply) | StrOutputParser()).invoke(payload)

    return {"text": text, "intent": entry["intent"], "score": score, "sentiment": sentiment,
            "status": status, "ms": round((time.perf_counter() - start) * 1000, 1)}


st.set_page_config(page_title="AI Support Chatbot (Compact)", page_icon="💬", layout="centered")
st.title("💬 AI Customer Support Chatbot")
st.caption("24/7 Support • Fast Response • Less Manual Work • Better Customer Experience")

with st.sidebar:
    st.header("Customer & LLM")
    cust_name = st.text_input("Customer Name", "Aarav Sharma")
    cust_tier = st.selectbox("Tier", ["Standard", "Gold", "Platinum"], index=1)
    cust_order = st.text_input("Order ID (optional)", "ORD-1001")
    openai_key = st.text_input("OpenAI API Key (optional)", type="password")
    if st.button("Clear Chat", width="stretch"):
        st.session_state.chat = []

st.session_state.setdefault("chat", [])
for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if "meta" in m:
            st.caption(m["meta"])

if prompt := st.chat_input("Ask anything (e.g., Where is my order ORD-1001?)"):
    st.session_state.chat.append({"role": "user", "content": prompt})
    res = generate_answer(prompt, cust_name, cust_tier, cust_order, openai_key)
    meta = f"Intent: `{res['intent']}` ({res['score']}) | Sentiment: `{res['sentiment']}` | {res['status']} | ⚡ {res['ms']} ms"
    st.session_state.chat.append({"role": "assistant", "content": res["text"], "meta": meta})
    st.rerun()
