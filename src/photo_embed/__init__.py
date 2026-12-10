"""Semantic photo search prototype."""


def version() -> str:
    """The installed version (pyproject.toml's), or "dev" when not installed as a package."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as dist_version

    try:
        return dist_version("photo-embed")
    except PackageNotFoundError:
        return "dev"
