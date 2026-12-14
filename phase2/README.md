# Phase 2: Offline Knowledge-Based Personal Finance Chatbot (BCS515B)

This folder contains an offline, explainable finance chatbot built from first-order logic, forward/backward chaining, and TF-IDF intent matching. It makes no LLM or external API calls.

## Folder Structure

- [`intent.py`](intent.py) — Offline intent recognition (`scikit-learn` TF-IDF + cosine similarity) and regex slot extraction (`category`, `merchant`, `month`, `amount`).
- [`kb.py`](kb.py) — `Rule` and `KnowledgeBase` classes, `facts_from_chat_tools()` adapter for Phase 1 CSV/statement data, 4 sample facts/rules, and 19 documented finance domain rules.
- [`engine.py`](engine.py) — First-order unification, data-driven forward chaining, goal-driven backward chaining, built-in comparisons, and proof trees.
- [`dialogue.py`](dialogue.py) — Stateful conversation manager with follow-up questions for missing slots and `"Why?"` proof-tree formatting.
- [`cli.py`](cli.py) — Offline terminal chatbot.
- [`ui.py`](ui.py) — Offline Streamlit UI.
- [`run_queries.py`](run_queries.py) — Runs the 10 test queries and reports response times.

## Assignment Checklist (Per Section 7 & Section 8)

1. Implement `unify()`, `forward_chain()`, and `backward_chain()` in `phase2/engine.py`. **Complete.**
2. Write at least **15 domain rules** in `DOMAIN_RULES` inside `phase2/kb.py`. **Complete (19 rules).**
3. Test the engine with `pytest` and `python3 -m phase2.run_queries`. **Complete.**
4. Compare 10 queries, include Forward/Backward/Resolution proof trees, and disclose AI use in the report. See [`REPORT.md`](REPORT.md).

Thresholds in the domain rules are explicit illustrative heuristics, not personalized financial advice. The report's query comparison uses the bundled synthetic data; the Phase 1 and Phase 2 period defaults differ and are noted there.

## How to Run (Offline)

### Terminal CLI
```bash
# Using the 4-fact sample KB:
python3 -m phase2.cli

# Using your CSV statement data:
python3 -m phase2.cli --csv data/synthetic_labeled.csv
```

### Streamlit UI
```bash
streamlit run phase2/ui.py
```

### 10-Query Test Runner
```bash
python3 -m phase2.run_queries
```

### Unit Tests
```bash
python3 -m pytest tests/test_phase2.py
```
