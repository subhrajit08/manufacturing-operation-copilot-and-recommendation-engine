from copilot.seed.generator import generate_dataset


def test_generator_is_deterministic_and_meets_scale():
    ds1 = generate_dataset(seed=42, num_candidates=6200)
    ds2 = generate_dataset(seed=42, num_candidates=6200)

    assert len(ds1.machines) == 50
    assert len(ds1.candidates) >= 6200
    assert len(ds1.sops) >= 200
    assert len(ds1.sop_chunks) >= 600
    assert len(ds1.eval_queries) >= 50
    assert any(q.is_negative for q in ds1.eval_queries)
    assert any(not q.is_negative for q in ds1.eval_queries)

    assert ds1.candidates[0].candidate_id == ds2.candidates[0].candidate_id
    assert ds1.sops[0].sop_id.startswith("SOP-")
    assert ds1.sop_chunks[0].chunk_id.startswith("SOP-")
    # Verify realistic multi-fault coverage and positive stock distribution
    fault_codes = {c.fault_code for c in ds1.candidates}
    assert len(fault_codes) >= 10
    assert any(c.stock > 0 for c in ds1.candidates)
    assert any(c.stock == 0 for c in ds1.candidates)
