"""Quick demo showing ctxpack in action on a small retrieval scenario."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ctxpack import Chunk, pack

chunks = [
    Chunk("Paris is the capital of France.", relevance=0.92, token_count=8, id="paris"),
    Chunk("The Eiffel Tower was built in 1889.", relevance=0.85, token_count=9, id="eiffel"),
    Chunk("France is located in Western Europe.", relevance=0.78, token_count=7, id="europe"),
    Chunk("Python is a programming language.", relevance=0.15, token_count=7, id="python"),
    Chunk("The Seine river flows through Paris.", relevance=0.71, token_count=9, id="seine"),
    Chunk("Machine learning uses statistical models.", relevance=0.10, token_count=6, id="ml"),
    Chunk("The Louvre houses the Mona Lisa.", relevance=0.65, token_count=8, id="louvre"),
    Chunk("Napoleon was a French emperor.", relevance=0.55, token_count=7, id="napoleon"),
]

print("Query: 'What is the capital of France?'\n")
print("Available chunks (sorted by retriever score):")
for c in sorted(chunks, key=lambda x: x.relevance, reverse=True):
    print(f"  [{c.relevance:.2f}] {c.text}")

for strategy in ["naive", "ends_first", "optimal"]:
    result = pack(chunks, budget=50, strategy=strategy)
    print(f"\n--- {strategy} (effective score: {result.effective_score:.4f}) ---")
    for i, c in enumerate(result.ordered_chunks):
        print(f"  pos {i}: [{c.relevance:.2f}] {c.text}")
