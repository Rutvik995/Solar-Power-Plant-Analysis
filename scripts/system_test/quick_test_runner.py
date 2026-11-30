"""
quick_test_runner.py — Verify A4, B5, G2, H1, H2, F1 directly through the graph.
"""

from solar_agent.graph.graph import build_graph

g = build_graph(mode="replay")  # or live, or mock

queries = {
    "A4": "List the inverters in Block A of Plant 1.",
    "B5": "Which block in Plant 4 performed worst in September?",
    "G2": "Which block does P1_Block_C_INV_03 belong to and what is its rated capacity?",
    "H1": "What was the capacity, PR, soiling and faults of Plant 3 for September?",
    "H2": "Which plant has the most inverters and what is its PR?",
    "F1": "What was the PR of Plant 9 in September 2026?",
}

for q_id, q_text in queries.items():
    print(f"\n==================== {q_id}: {q_text} ====================")
    try:
        res = g.invoke({"user_query": q_text})
        print("Headline:", res.get("headline"))
        print("Explanation:", res.get("explanation"))
        if res.get("key_points"):
            print("Key Points:", res.get("key_points"))
        print("LLM calls:", res.get("llm_calls"))
    except Exception as exc:
        print("Error:", exc)
