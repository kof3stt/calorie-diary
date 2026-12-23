"""Define response schemas for the product catalog."""

from decimal import Decimal
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Nutrition(BaseModel):
    """Represent nutritional values for a given amount of food.

    Attributes:
        kcal: Energy in kilocalories.
        protein_g: Protein content in grams.
        fat_g: Fat content in grams.
        carbs_g: Carbohydrate content in grams.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(allow_inf_nan=False)

    kcal: Decimal = Field(
        ge=0,
        description="Энергетическая ценность в килокалориях",
        examples=["356.00", "280.00"],
    )
    protein_g: Decimal = Field(
        ge=0,
        description="Количество белков в граммах",
        examples=["25.00", "28.00"],
    )
    fat_g: Decimal = Field(
        ge=0,
        description="Количество жиров в граммах",
        examples=["27.00", "17.00"],
    )
    carbs_g: Decimal = Field(
        ge=0,
        description="Количество углеводов в граммах",
        examples=["2.20", "3.10"],
    )


class ProductResponse(BaseModel):
    """Describe a single product in the catalog.

    Attributes:
        product_id: Identifier of the product in the database.
        name_ru: Russian display name of the product.
        nutrition_per_100g: Nutritional values per 100 grams of the product.
    """

    product_id: int = Field(
        gt=0,
        description="Идентификатор продукта в справочнике",
        examples=[101, 102],
    )
    name_ru: str = Field(
        min_length=1,
        description="Название продукта на русском языке",
        examples=["Сыр Гауда", "Сыр Моцарелла"],
    )
    nutrition_per_100g: Nutrition = Field(
        description="Пищевая ценность продукта на 100 граммов",
    )


class ProductListResponse(BaseModel):
    """Represent a page of products matching the search criteria.

    Attributes:
        items: Products on the current page.
        total: Total number of matching products before pagination.
        limit: Maximum number of products requested for the page.
        offset: Number of matching products to skip.
    """

    items: list[ProductResponse] = Field(
        description="Продукты на текущей странице",
    )
    total: int = Field(
        ge=0,
        description="Общее количество продуктов по заданным критериям",
        examples=[0, 3, 125],
    )
    limit: int = Field(
        gt=0,
        description="Максимальное количество продуктов на странице",
        examples=[5, 10, 20],
    )
    offset: int = Field(
        ge=0,
        description="Количество пропускаемых продуктов",
        examples=[0, 10, 20],
    )

    @model_validator(mode="after")
    def validate_page(self) -> Self:
        """Check that the page fits within the requested range.

        Returns:
            The validated page of products.

        Raises:
            ValueError: If the page exceeds the limit or the available results.
        """
        if len(self.items) > self.limit:
            raise ValueError("Количество продуктов на странице превышает limit")

        if self.items and self.offset + len(self.items) > self.total:
            raise ValueError("Количество продуктов не согласуется с total и offset")

        return self
