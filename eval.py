"""Measure retrieval and answer quality. Run: python eval.py"""
import json

from rag import RagIndex

index = RagIndex("data")
cases = json.load(open("eval_set.json"))
retrieval_hits = answer_hits = 0

for case in cases:
    answer, hits = index.answer(case["question"])
    keywords = [kw.lower() for kw in case["keywords"]]
    retrieved = " ".join(h["text"] for h in hits).lower()
    r_ok = all(kw in retrieved for kw in keywords)
    a_ok = all(kw in answer.lower() for kw in keywords)
    retrieval_hits += r_ok
    answer_hits += a_ok
    print(f"retrieval={'OK ' if r_ok else 'MISS'} answer={'OK ' if a_ok else 'MISS'} | {case['question']}")

n = len(cases)
print(f"\nRetrieval hit rate: {retrieval_hits}/{n} = {retrieval_hits/n:.0%}")
print(f"Answer accuracy:    {answer_hits}/{n} = {answer_hits/n:.0%}")
