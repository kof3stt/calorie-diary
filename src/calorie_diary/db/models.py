"""Define the ORM models for the calorie diary database."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Index,
    Numeric,
    SmallInteger,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from calorie_diary.db.base import Base


class User(Base):
    """Store the Telegram profile of a calorie diary user.

    Attributes:
        id: Internal database identifier.
        telegram_id: Unique identifier of the user in Telegram.
        username: Telegram username, if available.
        first_name: First name from the Telegram profile.
        last_name: Last name from the Telegram profile, if available.
        created_at: Time of the user's first registration.
    """

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(
            "telegram_id > 0 AND telegram_id < 4503599627370496",
            name="telegram_id_range",
        ),
        CheckConstraint("btrim(first_name) <> ''", name="first_name_not_blank"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    telegram_id: Mapped[int] = mapped_column(BigInteger, unique=True)
    username: Mapped[str | None] = mapped_column(String())
    first_name: Mapped[str] = mapped_column(String())
    last_name: Mapped[str | None] = mapped_column(String())
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    predictions: Mapped[list[Prediction]] = relationship(
        back_populates="user", passive_deletes="all"
    )
    meals: Mapped[list[Meal]] = relationship(
        back_populates="user", passive_deletes="all"
    )


class ModelClass(Base):
    """Store a classifier label and its display name.

    Attributes:
        id: Internal database identifier.
        name: Unique label used by the classifier.
        name_ru: Russian name displayed to the user.
    """

    __tablename__ = "model_classes"
    __table_args__ = (
        CheckConstraint("btrim(name) <> ''", name="name_not_blank"),
        CheckConstraint("btrim(name_ru) <> ''", name="name_ru_not_blank"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(String(), unique=True)
    name_ru: Mapped[str] = mapped_column(String())

    candidates: Mapped[list[PredictionCandidateRow]] = relationship(
        back_populates="model_class", passive_deletes="all"
    )
    product_links: Mapped[list[ClassProduct]] = relationship(
        back_populates="model_class", cascade="all, delete-orphan", passive_deletes=True
    )


class Product(Base):
    """Describe a food product and its nutritional values per 100 grams.

    Attributes:
        id: Internal database identifier.
        name_ru: Russian name displayed to the user.
        kcal_per_100g: Kilocalories per 100 grams.
        protein_per_100g: Grams of protein per 100 grams.
        fat_per_100g: Grams of fat per 100 grams.
        carbs_per_100g: Grams of carbohydrates per 100 grams.
    """

    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("btrim(name_ru) <> ''", name="name_ru_not_blank"),
        CheckConstraint(
            "kcal_per_100g >= 0 AND kcal_per_100g < 'Infinity'::numeric",
            name="kcal_per_100g_valid",
        ),
        CheckConstraint(
            "protein_per_100g >= 0 AND protein_per_100g < 'Infinity'::numeric",
            name="protein_per_100g_valid",
        ),
        CheckConstraint(
            "fat_per_100g >= 0 AND fat_per_100g < 'Infinity'::numeric",
            name="fat_per_100g_valid",
        ),
        CheckConstraint(
            "carbs_per_100g >= 0 AND carbs_per_100g < 'Infinity'::numeric",
            name="carbs_per_100g_valid",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    name_ru: Mapped[str] = mapped_column(String())
    kcal_per_100g: Mapped[Decimal] = mapped_column(Numeric(asdecimal=True))
    protein_per_100g: Mapped[Decimal] = mapped_column(Numeric(asdecimal=True))
    fat_per_100g: Mapped[Decimal] = mapped_column(Numeric(asdecimal=True))
    carbs_per_100g: Mapped[Decimal] = mapped_column(Numeric(asdecimal=True))

    class_links: Mapped[list[ClassProduct]] = relationship(
        back_populates="product", cascade="all, delete-orphan", passive_deletes=True
    )
    meals: Mapped[list[Meal]] = relationship(
        back_populates="product", passive_deletes="all"
    )


class ClassProduct(Base):
    """Link a classifier label to a food product.

    Attributes:
        class_id: Identifier of the linked model class.
        product_id: Identifier of the linked product.
    """

    __tablename__ = "class_products"

    class_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("model_classes.id", ondelete="CASCADE"),
        primary_key=True,
    )
    product_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("products.id", ondelete="CASCADE"),
        primary_key=True,
    )

    model_class: Mapped[ModelClass] = relationship(back_populates="product_links")
    product: Mapped[Product] = relationship(back_populates="class_links")


class Prediction(Base):
    """Store the result of one food recognition request.

    Attributes:
        id: Internal identifier of the prediction.
        user_id: Identifier of the user who requested the prediction.
        model_name: Model name at the time of recognition.
        model_version: Model version, if recorded.
        inference_time_ms: Inference duration in milliseconds.
        created_at: Time when the prediction was saved.
    """

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint(
            "inference_time_ms >= 0 AND inference_time_ms < 'Infinity'::float8",
            name="inference_time_ms_valid",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("users.id", ondelete="RESTRICT")
    )
    model_name: Mapped[str] = mapped_column(String())
    model_version: Mapped[str | None] = mapped_column(String())
    inference_time_ms: Mapped[float] = mapped_column(Double)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    user: Mapped[User] = relationship(back_populates="predictions")
    candidates: Mapped[list[PredictionCandidateRow]] = relationship(
        back_populates="prediction",
        order_by="PredictionCandidateRow.rank",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    meal: Mapped[Meal | None] = relationship(
        back_populates="prediction", passive_deletes="all"
    )


class PredictionCandidateRow(Base):
    """Store one ranked candidate for a prediction.

    Attributes:
        prediction_id: Identifier of the parent prediction.
        class_id: Identifier of the predicted model class.
        rank: Position of the candidate from 1 to 3.
        score: Model score between 0 and 1, inclusive.
    """

    __tablename__ = "prediction_candidates"
    __table_args__ = (
        UniqueConstraint(
            "prediction_id",
            "class_id",
            name="uq_prediction_candidates_prediction_id_class_id",
        ),
        CheckConstraint("rank BETWEEN 1 AND 3", name="rank_range"),
        CheckConstraint("score BETWEEN 0 AND 1", name="score_range"),
    )

    prediction_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("predictions.id", ondelete="CASCADE"),
        primary_key=True,
    )
    class_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("model_classes.id", ondelete="RESTRICT")
    )
    rank: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    score: Mapped[float] = mapped_column(Double)

    prediction: Mapped[Prediction] = relationship(back_populates="candidates")
    model_class: Mapped[ModelClass] = relationship(back_populates="candidates")


class Meal(Base):
    """Store a portion recorded in the user's food diary.

    Attributes:
        id: Internal identifier of the diary entry.
        user_id: Identifier of the user who owns the entry.
        prediction_id: Identifier of the associated prediction, if available.
        product_id: Identifier of the selected product.
        weight_g: Portion weight in grams.
        kcal: Kilocalories in the saved portion.
        protein_g: Grams of protein in the saved portion.
        fat_g: Grams of fat in the saved portion.
        carbs_g: Grams of carbohydrates in the saved portion.
        eaten_at: Time when the user ate the portion.
        created_at: Time when the entry was saved.
    """

    __tablename__ = "meals"
    __table_args__ = (
        CheckConstraint(
            "weight_g > 0 AND weight_g < 'Infinity'::numeric",
            name="weight_g_valid",
        ),
        CheckConstraint("kcal >= 0 AND kcal < 'Infinity'::numeric", name="kcal_valid"),
        CheckConstraint(
            "protein_g >= 0 AND protein_g < 'Infinity'::numeric",
            name="protein_g_valid",
        ),
        CheckConstraint(
            "fat_g >= 0 AND fat_g < 'Infinity'::numeric",
            name="fat_g_valid",
        ),
        CheckConstraint(
            "carbs_g >= 0 AND carbs_g < 'Infinity'::numeric",
            name="carbs_g_valid",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("users.id", ondelete="RESTRICT")
    )
    prediction_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("predictions.id", ondelete="SET NULL"), unique=True
    )
    product_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("products.id", ondelete="RESTRICT")
    )
    weight_g: Mapped[Decimal] = mapped_column(Numeric(asdecimal=True))
    kcal: Mapped[Decimal] = mapped_column(Numeric(asdecimal=True))
    protein_g: Mapped[Decimal] = mapped_column(Numeric(asdecimal=True))
    fat_g: Mapped[Decimal] = mapped_column(Numeric(asdecimal=True))
    carbs_g: Mapped[Decimal] = mapped_column(Numeric(asdecimal=True))
    eaten_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    user: Mapped[User] = relationship(back_populates="meals")
    prediction: Mapped[Prediction | None] = relationship(back_populates="meal")
    product: Mapped[Product] = relationship(back_populates="meals")


Index(
    "ix_predictions_owner_time",
    Prediction.user_id,
    Prediction.created_at.desc(),
    Prediction.id.desc(),
)
Index(
    "ix_candidates_class_rank",
    PredictionCandidateRow.class_id,
    PredictionCandidateRow.rank,
    PredictionCandidateRow.prediction_id,
)
Index("ix_class_products_product", ClassProduct.product_id)
Index("ix_meals_owner_time", Meal.user_id, Meal.eaten_at.desc(), Meal.id.desc())
Index("ix_meals_product", Meal.product_id)
