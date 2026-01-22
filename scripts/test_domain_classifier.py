# pyright: reportUndefinedVariable=false
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from app.agents.domain_classifier import DomainClassifier

dc = DomainClassifier()

tests = [
    "Is it true that vaccines can change DNA?",
    "Can I print ballots at home and mail them in?",
    "This crypto site says I can double my money instantly",
    "Will turning off my phone erase its memory?",
    "Is climate change fake?",
]

for t in tests:
    result = dc.classify(t)
    print("\nQuery:", t)
    print("Predicted Domain:", result.domain)
    print("Confidence:", result.confidence)
    print("Top Evidence:")
    for e in result.evidence[:2]:
        print(" -", e["seed_text"])
