"""Structured JSON logging and Prometheus metrics."""

import logging
import sys

import structlog
from prometheus_client import Counter, Histogram

REQUEST_LATENCY = Histogram(
    "copilot_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["endpoint", "method", "status"],
    buckets=(0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

EVENTS_INGESTED = Counter(
    "copilot_events_ingested_total",
    "Total telemetry events ingested",
    ["machine_type", "correlated"],
)

RANKER_LATENCY = Histogram(
    "copilot_ranker_duration_seconds",
    "Recommendation ranker latency in seconds",
    ["strategy", "cache_hit"],
    buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)

RETRIEVAL_LATENCY = Histogram(
    "copilot_retrieval_duration_seconds",
    "Hybrid retrieval latency in seconds",
    ["mode"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
)

CACHE_HITS = Counter(
    "copilot_cache_requests_total",
    "Cache lookups by layer and outcome",
    ["layer", "outcome"],
)

COPILOT_GROUNDING = Counter(
    "copilot_rag_grounding_total",
    "Groundedness outcome for copilot RAG responses",
    ["status"],
)


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog JSON output for production log aggregation."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=numeric_level,
        force=True,
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a structured logger bound with component name."""
    return structlog.get_logger(component=name)
