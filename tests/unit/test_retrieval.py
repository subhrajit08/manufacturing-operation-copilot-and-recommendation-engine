import pytest

from copilot.retrieval.bm25_index import BM25ChunkIndex, tokenize_technical_text
from copilot.retrieval.hybrid import HybridRetriever, calibrate_and_fuse
from copilot.retrieval.schemas import RetrievalRequest


def test_tokenizer_preserves_error_codes_and_part_numbers():
    tokens = tokenize_technical_text("Inspect ERR-402 on SKF-7208-BECBP spindle bearing!")
    assert "err-402" in tokens
    assert "skf-7208-becbp" in tokens
    assert "spindle" in tokens


def test_bm25_matches_exact_error_code_over_generic_text():
    chunks = [
        {
            "chunk_id": "SOP-001#0",
            "sop_id": "SOP-001",
            "title": "Spindle Cooling",
            "machine_type": "CNC_MILL",
            "fault_code": "BEARING_THERMAL_ANOMALY",
            "text": "Reset ERR-402 thermal trip relay and inspect coolant pump SKF-7208-BECBP.",
        },
        {
            "chunk_id": "SOP-002#0",
            "sop_id": "SOP-002",
            "title": "General Safety",
            "machine_type": "CNC_MILL",
            "fault_code": "SPINDLE_CHATTER_RESONANCE",
            "text": "Wear safety glasses and inspect general machine guards before startup.",
        },
    ]
    idx = BM25ChunkIndex.from_chunks(chunks)
    hits = idx.search("ERR-402 SKF-7208-BECBP", top_k=2)
    assert len(hits) == 1
    assert hits[0][0]["chunk_id"] == "SOP-001#0"
    assert hits[0][1] > 0.0


def test_calibrated_fusion_rejects_low_noise_and_rewards_dual_match():
    fused_strong = calibrate_and_fuse(
        dense_score=0.88,
        bm25_score=9.0,
        dense_weight=0.6,
        bm25_weight=0.4,
        bm25_sat_k=6.0,
    )
    fused_noise = calibrate_and_fuse(
        dense_score=0.18,
        bm25_score=0.2,
        dense_weight=0.6,
        bm25_weight=0.4,
        bm25_sat_k=6.0,
    )
    assert 0.75 <= fused_strong <= 1.0
    assert fused_noise < 0.20


@pytest.mark.asyncio
async def test_hybrid_retriever_combines_qdrant_and_bm25_with_06_04_weights():
    chunks = [
        {
            "chunk_id": "SOP-001#0",
            "sop_id": "SOP-001",
            "title": "Bearing Thermal",
            "machine_type": "CNC_MILL",
            "fault_code": "BEARING_THERMAL_ANOMALY",
            "text": "Spindle thermal runaway ERR-402 replace SKF-7208-BECBP bearing.",
        },
        {
            "chunk_id": "SOP-002#0",
            "sop_id": "SOP-002",
            "title": "Coolant Check",
            "machine_type": "CNC_MILL",
            "fault_code": "COOLANT_PRESSURE_DROP",
            "text": "Check coolant filter housing ALM-108.",
        },
    ]

    class FakeEmbedder:
        async def embed_query(self, text: str) -> list[float]:
            return [0.1] * 384

    class FakePoint:
        def __init__(self, payload: dict, score: float):
            self.payload = payload
            self.score = score

    class FakeResp:
        def __init__(self, points):
            self.points = points

    class FakeQdrant:
        async def query_points(self, **kwargs):
            return FakeResp(
                [
                    FakePoint(chunks[0], 0.91),
                    FakePoint(chunks[1], 0.42),
                ]
            )

    retriever = HybridRetriever(
        qdrant_client=FakeQdrant(),
        embedder=FakeEmbedder(),
        bm25_index=BM25ChunkIndex.from_chunks(chunks),
        collection_name="manufacturing_sops",
    )
    res = await retriever.search(
        RetrievalRequest(query="ERR-402 SKF-7208-BECBP bearing overheating", top_k=2, mode="hybrid")
    )
    assert res.chunks[0].chunk_id == "SOP-001#0"
    assert res.top_score >= 0.65
