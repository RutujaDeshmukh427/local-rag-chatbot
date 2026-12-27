from rag import retrieve

for r in retrieve("How many total credits are in the AI and Data Science curriculum?", top_k=5, min_score=None):
    print(f"p.{r['page']}-{r['page_end']}  score={r['score']:.3f}  contains '163': {'163' in r['text']}")
