import tomllib
from pathlib import Path
from typing import Any


def read_config(input_config: str | Path) -> dict[str, Any]:
    """
    Read model settings from a TOML configuration file.

    Parameters
    ----------
    input_config : str | Path
        Path to the experiment's TOML file, relative to the current working
        directory if given as a relative path.

    Returns
    -------
    dict
        Parsed TOML settings. The runner uses these settings to load data,
        choose the model, and configure evaluation.
    """
    # Open input file and return config loaded from toml file.
    with Path(input_config).open("rb") as source:
        return tomllib.load(source)
