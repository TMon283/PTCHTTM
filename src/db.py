"""Database layer (SQLAlchemy) supporting both SQLite (local) and PostgreSQL (Docker/Production).

Stores:
- `review_predictions`: Historical analyzed reviews (crawled + live API inference logs)
- `user_feedback`: Human-in-the-loop label corrections for future retraining loops
"""
from __future__ import annotations

import os
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, func
from sqlalchemy.orm import declarative_base, sessionmaker

DEFAULT_DB_URL = "sqlite:///data/app.db"
Base = declarative_base()


class ReviewPrediction(Base):
    __tablename__ = "review_predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    review_id = Column(String(128), index=True, nullable=True)
    source = Column(String(32), index=True, default="api")
    product_id = Column(String(128), default="unknown")
    product_name = Column(String(256), default="Đánh giá trực tiếp")
    category = Column(String(64), default="general")
    content = Column(Text, nullable=False)
    rating = Column(Integer, nullable=True)
    sentiment = Column(String(32), index=True, nullable=False)
    confidence = Column(Float, nullable=False)
    aspects = Column(String(256), default="")  # pipe-separated e.g. BATTERY|CAMERA
    model_version = Column(String(64), default="visobert-onnx-int8")
    latency_ms = Column(Float, default=0.0)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), index=True)


class UserFeedback(Base):
    __tablename__ = "user_feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(Integer, nullable=True)
    original_text = Column(Text, nullable=False)
    predicted_sentiment = Column(String(32), nullable=False)
    corrected_sentiment = Column(String(32), nullable=False)
    predicted_aspects = Column(String(256), default="")
    corrected_aspects = Column(String(256), default="")
    note = Column(Text, default="")
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


def get_engine(db_url: str | None = None):
    url = db_url or os.environ.get("DATABASE_URL", DEFAULT_DB_URL)
    if url.startswith("sqlite:///"):
        path = url.replace("sqlite:///", "", 1)
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_pre_ping=True)


def init_db(db_url: str | None = None):
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)


def log_prediction(
    session_factory,
    *,
    content: str,
    sentiment: str,
    confidence: float,
    aspects: list[str],
    model_version: str,
    latency_ms: float = 0.0,
    source: str = "api",
    product_name: str = "Đánh giá trực tiếp",
    product_id: str = "live",
    category: str = "general",
    rating: int | None = None,
    review_id: str | None = None,
) -> int:
    with session_factory() as db:
        rec = ReviewPrediction(
            review_id=review_id,
            source=source,
            product_id=product_id,
            product_name=product_name,
            category=category,
            content=content,
            rating=rating,
            sentiment=sentiment,
            confidence=confidence,
            aspects="|".join(aspects),
            model_version=model_version,
            latency_ms=latency_ms,
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        return int(rec.id)


def log_feedback(
    session_factory,
    *,
    original_text: str,
    predicted_sentiment: str,
    corrected_sentiment: str,
    predicted_aspects: list[str],
    corrected_aspects: list[str],
    prediction_id: int | None = None,
    note: str = "",
) -> int:
    with session_factory() as db:
        fb = UserFeedback(
            prediction_id=prediction_id,
            original_text=original_text,
            predicted_sentiment=predicted_sentiment,
            corrected_sentiment=corrected_sentiment,
            predicted_aspects="|".join(predicted_aspects),
            corrected_aspects="|".join(corrected_aspects),
            note=note,
        )
        db.add(fb)
        db.commit()
        db.refresh(fb)
        return int(fb.id)


def seed_predictions_from_df(session_factory, df: pd.DataFrame, clear_existing: bool = True) -> int:
    """Bulk-load analyzed multi-source reviews into the database."""
    with session_factory() as db:
        if clear_existing:
            db.query(ReviewPrediction).delete()
            db.commit()
        objs = []
        for row in df.to_dict(orient="records"):
            dt_val = pd.to_datetime(row.get("created_at"), errors="coerce")
            if pd.isna(dt_val):
                dt_py = datetime.now(UTC)
            else:
                dt_py = dt_val.to_pydatetime().replace(tzinfo=None)
            rating_val = row.get("rating")
            rating_int = int(rating_val) if pd.notna(rating_val) else None
            objs.append(
                ReviewPrediction(
                    review_id=str(row.get("review_id") or ""),
                    source=str(row.get("source") or "visfd"),
                    product_id=str(row.get("product_id") or "p0"),
                    product_name=str(row.get("product_name") or "Sản phẩm"),
                    category=str(row.get("category") or "electronics"),
                    content=str(row.get("text") or row.get("content") or ""),
                    rating=rating_int,
                    sentiment=str(row.get("sentiment") or "trung tính"),
                    confidence=float(row.get("confidence") or 0.0),
                    aspects=str(row.get("aspects") or ""),
                    model_version=str(row.get("model_version") or "visobert-onnx-int8"),
                    latency_ms=float(row.get("latency_ms") or 0.0),
                    created_at=dt_py,
                )
            )
        db.bulk_save_objects(objs)
        db.commit()
        return len(objs)


def get_summary_stats(session_factory) -> dict:
    with session_factory() as db:
        total = db.query(func.count(ReviewPrediction.id)).scalar() or 0
        fb_count = db.query(func.count(UserFeedback.id)).scalar() or 0
        by_sent = dict(
            db.query(ReviewPrediction.sentiment, func.count(ReviewPrediction.id))
            .group_by(ReviewPrediction.sentiment)
            .all()
        )
        by_src = dict(
            db.query(ReviewPrediction.source, func.count(ReviewPrediction.id))
            .group_by(ReviewPrediction.source)
            .all()
        )
        return {
            "total_predictions": int(total),
            "total_feedback": int(fb_count),
            "by_sentiment": {str(k): int(v) for k, v in by_sent.items()},
            "by_source": {str(k): int(v) for k, v in by_src.items()},
        }


def load_predictions_df(db_url: str | None = None, limit: int = 10000) -> pd.DataFrame:
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)
    query = f"SELECT * FROM review_predictions ORDER BY created_at DESC LIMIT {int(limit)}"
    df = pd.read_sql(query, engine)
    if not df.empty and "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    return df
