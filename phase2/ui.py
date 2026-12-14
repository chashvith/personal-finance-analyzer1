"""Offline Streamlit UI for the Phase 2 Personal Finance Logic Chatbot.

Run with:
    streamlit run phase2/ui.py
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.chat_tools import ChatTools
from phase2.dialogue import DialogueManager
from phase2.kb import DOMAIN_RULES, SAMPLE_RULES, KnowledgeBase, facts_from_chat_tools, load_sample_kb

DEFAULT_CSV = ROOT / "data" / "synthetic_labeled.csv"
DEFAULT_BUDGETS = {
    "Groceries": 7000.0,
    "Dining Out": 3500.0,
    "Food Delivery": 2500.0,
    "Rent": 18000.0,
    "Transport": 3000.0,
    "Shopping": 4000.0,
}


def init_kb(uploaded_file, use_sample_csv: bool) -> KnowledgeBase:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        tools = ChatTools(df, budgets=DEFAULT_BUDGETS)
        kb = KnowledgeBase(rules=list(SAMPLE_RULES) + list(DOMAIN_RULES))
        for fact in facts_from_chat_tools(tools):
            kb.add_fact(fact)
        return kb
    if use_sample_csv and DEFAULT_CSV.exists():
        df = pd.read_csv(DEFAULT_CSV)
        tools = ChatTools(df, budgets=DEFAULT_BUDGETS)
        kb = KnowledgeBase(rules=list(SAMPLE_RULES) + list(DOMAIN_RULES))
        for fact in facts_from_chat_tools(tools):
            kb.add_fact(fact)
        return kb
    return load_sample_kb()


st.set_page_config(page_title="Phase 2: Offline Logic Finance Bot", layout="wide")
st.title("Personal Finance Logic Chatbot (Phase 2 - 100% Offline)")
st.caption("BCS515B | First-Order Logic + TF-IDF Intent Recognition + Explainable Backward Chaining")

with st.sidebar:
    st.header("Knowledge Base Setup")
    uploaded = st.file_uploader("Upload Statement CSV", type=["csv"])
    use_csv = st.checkbox("Use synthetic_labeled.csv (else 4-fact sample KB)", value=True)
    if st.button("Reload Knowledge Base"):
        st.session_state.pop("dm", None)

if "dm" not in st.session_state:
    kb = init_kb(uploaded, use_csv)
    st.session_state.dm = DialogueManager(kb)
    st.session_state.messages = []

dm: DialogueManager = st.session_state.dm

col_chat, col_kb = st.columns([2, 1])

with col_kb:
    st.subheader(f"Facts ({len(dm.kb.facts)})")
    st.code("\n".join(str(f) for f in dm.kb.facts[:25]), language="python")
    st.subheader(f"Rules ({len(dm.kb.rules)})")
    for r in dm.kb.rules:
        st.markdown(f"**{r.name}**: `{r.head}` :- `{r.body}`")

with col_chat:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input("Ask about budgets, savings, subscriptions, anomalies, or 'Why?'")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        out = dm.reply(prompt)
        reply_text = f"**[{out['intent']}]**\n\n{out['text']}"
        st.session_state.messages.append({"role": "assistant", "content": reply_text})
        with st.chat_message("assistant"):
            st.markdown(reply_text)
