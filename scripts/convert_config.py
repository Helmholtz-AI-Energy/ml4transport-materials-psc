"""Convert legacy predictor configurations to flat TOML files."""

import argparse
import ast
import json
import tomllib
from pathlib import Path


def convert_config(input_config: str | Path) -> Path:
    """
    Write a TOML copy beside an input file and return its path.

    Setting names become lowercase and comments are discarded. Values are
    preserved, except Python tuples become TOML arrays. Existing output files
    are not overwritten.
    """
    source = Path(input_config)
    lines = []
    for statement in ast.parse(source.read_text()).body:
        if (
            not isinstance(statement, ast.Assign)
            or len(statement.targets) != 1
            or not isinstance(statement.targets[0], ast.Name)
        ):
            raise ValueError("Expected simple 'name = literal' assignments")
        name = statement.targets[0].id.lower()
        value = ast.literal_eval(statement.value)
        lines.append(f"{name} = {json.dumps(value)}")

    content = "\n".join(lines) + "\n"
    tomllib.loads(content)  # Validate before writing.
    destination = source.with_suffix(".toml")
    with destination.open("x") as output:
        output.write(content)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path, help="Input .inp files")
    for config in parser.parse_args().configs:
        print(convert_config(config))
