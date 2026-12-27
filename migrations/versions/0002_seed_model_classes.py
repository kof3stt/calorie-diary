"""Seed the classifier vocabulary.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-24 12:01:24.008664

"""

import csv
from pathlib import Path

import sqlalchemy as sa
from alembic import context, op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def _load_rows() -> list[dict[str, str]]:
    """Read and validate the model class dictionary.

    Returns:
        Validated class names and Russian display names in CSV order.

    Raises:
        ValueError: If the header, row count, values, or name order is invalid.
    """
    csv_path = Path(__file__).resolve().parents[1] / "data" / "0002_model_classes.csv"
    rows: list[dict[str, str]] = []

    with csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["name", "name_ru"]:
            raise ValueError("Expected the CSV header name,name_ru.")

        for row in reader:
            name = row["name"]
            name_ru = row["name_ru"]
            if (
                None in row
                or name is None
                or name_ru is None
                or not name.strip()
                or not name_ru.strip()
            ):
                raise ValueError(f"Invalid model class at CSV line {reader.line_num}.")

            rows.append({"name": name, "name_ru": name_ru})

    if len(rows) != 123:
        raise ValueError(f"Expected 123 model classes, found {len(rows)}.")

    names = [row["name"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("Model class names must be unique.")
    if names != sorted(names):
        raise ValueError("Model class names must be sorted.")

    return rows


def upgrade() -> None:
    """Populate the model class table from the validated dictionary."""
    model_classes = sa.table(
        "model_classes",
        sa.column("name", sa.String()),
        sa.column("name_ru", sa.String()),
    )
    op.bulk_insert(model_classes, _load_rows())


def downgrade() -> None:
    """Remove the seeded model classes if they have no references.

    Raises:
        RuntimeError: If there is no live connection or a class is in use.
    """
    if context.is_offline_mode():
        raise RuntimeError("Downgrade 0002 requires a live database connection.")

    connection = op.get_bind()
    model_classes = sa.table(
        "model_classes",
        sa.column("id", sa.BigInteger()),
        sa.column("name", sa.String()),
    )
    candidates = sa.table(
        "prediction_candidates", sa.column("class_id", sa.BigInteger())
    )
    product_links = sa.table("class_products", sa.column("class_id", sa.BigInteger()))

    names = [row["name"] for row in _load_rows()]
    class_ids = connection.scalars(
        sa.select(model_classes.c.id)
        .where(model_classes.c.name.in_(names))
        .order_by(model_classes.c.id)
        .with_for_update()
    ).all()

    if not class_ids:
        return

    has_references = connection.scalar(
        sa.select(
            sa.or_(
                sa.exists().where(candidates.c.class_id.in_(class_ids)),
                sa.exists().where(product_links.c.class_id.in_(class_ids)),
            )
        )
    )
    if has_references:
        raise RuntimeError("Cannot remove model classes that are still referenced.")

    connection.execute(
        sa.delete(model_classes).where(model_classes.c.id.in_(class_ids))
    )
