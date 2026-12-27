"""Check the installed package."""


def test_package_import() -> None:
    """Confirm that the package can be imported."""
    import calorie_diary

    assert calorie_diary is not None
