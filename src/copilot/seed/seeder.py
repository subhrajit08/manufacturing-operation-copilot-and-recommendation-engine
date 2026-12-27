"""Idempotent async CLI seeder for MySQL, Redis ZSETs/Hashes, and Qdrant."""

import asyncio
import uuid
from dataclasses import asdict

from fastembed import TextEmbedding
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams
from sqlalchemy.dialects.mysql import insert as mysql_insert

from copilot.clients.qdrant_client import create_qdrant_client
from copilot.clients.redis_client import create_redis_client
from copilot.config import Settings, get_settings
from copilot.db.models import ActionCandidate, Machine, SopChunk, SopDocument
from copilot.db.session import create_engine_and_sessionmaker, ensure_windows_selector_event_loop
from copilot.logging_metrics import configure_logging, get_logger
from copilot.seed.generator import SyntheticDataset, generate_dataset

logger = get_logger("seeder")


def compute_base_composite_score(
    urgency: float,
    fix_rate: float,
    mttr_min: int,
    stock: int,
) -> float:
    """Compute canonical multi-signal rank score aligned with BaselinePythonRanker & Redis ZSET."""
    mttr_eff = max(0.0, 1.0 - (mttr_min / 180.0))
    stock_bonus = 0.05 if stock > 0 else 0.0
    return round(0.45 * urgency + 0.35 * fix_rate + 0.20 * mttr_eff + stock_bonus, 6)


def chunk_uuid(chunk_id: str) -> str:
    """Deterministic UUIDv5 for Qdrant point IDs so upserts are idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"copilot:{chunk_id}"))


async def seed_mysql(dataset: SyntheticDataset, settings: Settings) -> None:
    """Upsert machines, 6,200+ candidates, SOP docs, and SOP chunks into MySQL."""
    engine, session_factory = create_engine_and_sessionmaker(settings)
    try:
        async with session_factory() as session:
            # Machines
            machine_rows = [asdict(m) for m in dataset.machines]
            stmt = mysql_insert(Machine).values(machine_rows)
            stmt = stmt.on_duplicate_key_update(
                line_id=stmt.inserted.line_id,
                machine_type=stmt.inserted.machine_type,
                model_name=stmt.inserted.model_name,
                thresholds=stmt.inserted.thresholds,
            )
            await session.execute(stmt)

            # Action Candidates in batches of 500
            for i in range(0, len(dataset.candidates), 500):
                batch = [asdict(c) for c in dataset.candidates[i : i + 500]]
                c_stmt = mysql_insert(ActionCandidate).values(batch)
                c_stmt = c_stmt.on_duplicate_key_update(
                    title=c_stmt.inserted.title,
                    urgency=c_stmt.inserted.urgency,
                    fix_rate=c_stmt.inserted.fix_rate,
                    mttr_min=c_stmt.inserted.mttr_min,
                    stock=c_stmt.inserted.stock,
                    cost=c_stmt.inserted.cost,
                    description=c_stmt.inserted.description,
                )
                await session.execute(c_stmt)

            # SOP Documents
            sop_rows = [asdict(s) for s in dataset.sops]
            for i in range(0, len(sop_rows), 200):
                s_stmt = mysql_insert(SopDocument).values(sop_rows[i : i + 200])
                s_stmt = s_stmt.on_duplicate_key_update(
                    title=s_stmt.inserted.title,
                    version=s_stmt.inserted.version,
                )
                await session.execute(s_stmt)

            # SOP Chunks
            chunk_rows = [asdict(ch) for ch in dataset.sop_chunks]
            for i in range(0, len(chunk_rows), 200):
                ch_stmt = mysql_insert(SopChunk).values(chunk_rows[i : i + 200])
                ch_stmt = ch_stmt.on_duplicate_key_update(
                    text=ch_stmt.inserted.text,
                    keywords=ch_stmt.inserted.keywords,
                )
                await session.execute(ch_stmt)

            await session.commit()
        logger.info(
            "mysql_seeded",
            machines=len(dataset.machines),
            candidates=len(dataset.candidates),
            sops=len(dataset.sops),
            chunks=len(dataset.sop_chunks),
        )
    finally:
        await engine.dispose()


async def seed_redis(dataset: SyntheticDataset, settings: Settings) -> None:
    """Populate fault-partitioned Redis Sorted Sets and candidate hashes."""
    redis = create_redis_client(settings)
    try:
        # Clear previous ranker keys to keep ZSETs exact on re-seed
        for pattern in ("rank:mt:*", "rank:fc:*"):
            keys = [k async for k in redis.scan_iter(match=pattern)]
            if keys:
                await redis.delete(*keys)

        for i in range(0, len(dataset.candidates), 500):
            batch = dataset.candidates[i : i + 500]
            pipe = redis.pipeline(transaction=False)
            for c in batch:
                score = compute_base_composite_score(
                    urgency=c.urgency,
                    fix_rate=c.fix_rate,
                    mttr_min=c.mttr_min,
                    stock=c.stock,
                )
                mt_fc_key = f"rank:mt:{c.machine_type}:fc:{c.fault_code}"
                fc_key = f"rank:fc:{c.fault_code}"
                pipe.zadd(mt_fc_key, {c.candidate_id: score})
                pipe.zadd(fc_key, {c.candidate_id: score})
                pipe.hset(
                    f"cand:{c.candidate_id}",
                    mapping={
                        "candidate_id": c.candidate_id,
                        "title": c.title,
                        "category": c.category,
                        "machine_type": c.machine_type,
                        "fault_code": c.fault_code,
                        "urgency": str(c.urgency),
                        "fix_rate": str(c.fix_rate),
                        "mttr_min": str(c.mttr_min),
                        "stock": str(c.stock),
                        "cost": str(c.cost),
                        "part_number": c.part_number,
                    },
                )
            await pipe.execute()

        # Also seed machine metadata hashes for fast O(1) lookup during event correlation
        pipe = redis.pipeline(transaction=False)
        for m in dataset.machines:
            pipe.hset(
                f"machine:{m.machine_id}",
                mapping={
                    "machine_id": m.machine_id,
                    "line_id": m.line_id,
                    "machine_type": m.machine_type,
                    "model_name": m.model_name,
                },
            )
        await pipe.execute()
        logger.info("redis_seeded", candidates=len(dataset.candidates), machines=len(dataset.machines))
    finally:
        await redis.aclose()


async def seed_qdrant(dataset: SyntheticDataset, settings: Settings) -> None:
    """Create Qdrant collection + payload indexes and upsert BAAI/bge-small-en-v1.5 vectors."""
    qdrant = create_qdrant_client(settings)
    try:
        exists = await qdrant.collection_exists(settings.qdrant_collection)
        if not exists:
            await qdrant.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=VectorParams(size=settings.embedding_dim, distance=Distance.COSINE),
            )
            for field in ("machine_type", "fault_code", "sop_id"):
                await qdrant.create_payload_index(
                    collection_name=settings.qdrant_collection,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )

        embedder = TextEmbedding(model_name=settings.embedding_model)
        texts = [c.text for c in dataset.sop_chunks]
        vectors = [vec.tolist() for vec in embedder.embed(texts, batch_size=64)]

        for i in range(0, len(dataset.sop_chunks), 64):
            chunk_batch = dataset.sop_chunks[i : i + 64]
            vec_batch = vectors[i : i + 64]
            points = [
                PointStruct(
                    id=chunk_uuid(ch.chunk_id),
                    vector=vec,
                    payload={
                        "chunk_id": ch.chunk_id,
                        "sop_id": ch.sop_id,
                        "chunk_index": ch.chunk_index,
                        "title": ch.title,
                        "machine_type": ch.machine_type,
                        "fault_code": ch.fault_code,
                        "text": ch.text,
                    },
                )
                for ch, vec in zip(chunk_batch, vec_batch, strict=True)
            ]
            await qdrant.upsert(collection_name=settings.qdrant_collection, points=points)
        logger.info("qdrant_seeded", chunks=len(dataset.sop_chunks))
    finally:
        await qdrant.close()


async def seed_all(settings: Settings | None = None) -> None:
    """Run full idempotent seed across MySQL, Redis, and Qdrant."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    dataset = generate_dataset(seed=42, num_candidates=6200)
    await seed_mysql(dataset, cfg)
    await seed_redis(dataset, cfg)
    await seed_qdrant(dataset, cfg)
    logger.info("seed_all_complete")


if __name__ == "__main__":
    ensure_windows_selector_event_loop()
    asyncio.run(seed_all())
