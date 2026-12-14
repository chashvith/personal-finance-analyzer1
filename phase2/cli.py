"""Offline terminal CLI for the Phase 2 Knowledge-Based Chatbot."""
from __future__ import annotations

import argparse
from pathlib import Path

from phase2.dialogue import DialogueManager
from phase2.kb import build_kb_from_csv, load_sample_kb

DEFAULT_BUDGETS = {
    "Groceries": 7000.0,
    "Dining Out": 3500.0,
    "Food Delivery": 2500.0,
    "Rent": 18000.0,
    "Transport": 3000.0,
    "Shopping": 4000.0,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Personal Finance Logic Chatbot (Phase 2)")
    parser.add_argument("--csv", type=Path, default=None, help="Path to bank/UPI transactions CSV")
    args = parser.parse_args()

    if args.csv and args.csv.exists():
        kb, _ = build_kb_from_csv(args.csv, budgets=DEFAULT_BUDGETS)
        print(f"Loaded KB from {args.csv} ({len(kb.facts)} facts, {len(kb.rules)} rules).")
    else:
        kb = load_sample_kb()
        print(f"Loaded sample KB ({len(kb.facts)} facts, {len(kb.rules)} rules).")

    dm = DialogueManager(kb)
    print("Type your question (or 'quit' to exit, 'why' to see the proof tree).\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not q:
            continue
        if q.lower() in {"quit", "exit"}:
            break
        out = dm.reply(q)
        print(f"Bot [{out['intent']}]: {out['text']}\n")


if __name__ == "__main__":
    main()
