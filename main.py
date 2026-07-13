"""
CLI entry point for the Autonomous Research Analyst.

Usage:
    python main.py                     # interactive prompt
    python main.py "your question"     # one-shot
"""
import sys
import os
from dotenv import load_dotenv

load_dotenv()

from agents.research_agent import run_research


def main():
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("Research question: ")

    print(f"\nResearching: {question}\n")
    report = run_research(question)

    print("\n\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    print(report)

    # Save to output/
    os.makedirs("output", exist_ok=True)
    out_path = os.path.join("output", "latest_report.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
