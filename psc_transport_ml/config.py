import tomllib
from pathlib import Path


def read_config(input_config: str | Path) -> dict:
    """
    Read model settings from a TOML configuration file.

    Parameters
    ----------
    input_config : str | Path
        Path to the input configuration file.

    Returns
    -------
    dict
        Input configuration dictionary.
    """
    # Open input file and return config loaded from toml file.
    with Path(input_config).open("rb") as source:
        return tomllib.load(source)
