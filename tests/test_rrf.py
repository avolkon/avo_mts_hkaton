from src.retrieval.hybrid import KnowledgeIndex


def test_rrf_merge_prefers_consensus():
    r1 = [("KB-0001", 1.0), ("KB-0002", 0.5)]
    r2 = [("KB-0001", 0.8), ("KB-0003", 0.4)]
    merged = KnowledgeIndex.rrf_merge([r1, r2], top_k=2)
    assert merged[0] == "KB-0001"