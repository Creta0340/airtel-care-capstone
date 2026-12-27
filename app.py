"""Part E4: Offline Streamlit care console."""

import json
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_store


@st.cache_resource
def load_rag_resources():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        cfg = json.load(f)
    chunks, embs = build_store("data/kb_articles.csv", strategy=cfg["strategy"])
    return cfg, chunks, embs


st.title("Airtel Care Assistant Console")

if "history" not in st.session_state:
    st.session_state.history = []

cfg, chunks, embs = load_rag_resources()

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        ans = answer_question(question, chunks, embs, cfg["k"], cfg["threshold"])
        outcome = ans
        if ans in (FALLBACK, REFUSAL):
            st.error(ans)
        else:
            st.success(ans)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.header("Query History")
for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
    st.sidebar.divider()