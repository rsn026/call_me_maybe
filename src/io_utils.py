"""CLI argument parsing, input loading, and output saving utilities."""

import argparse
import json
from pathlib import Path
from src.models import FunctionCallResult, FunctionDefinition, TestPrompt

FUN_PATH = "data/input/functions_definition.json"
INP_PATH = "data/input/function_calling_tests.json"
OUT_PATH = "data/output/function_calls.json"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for input and output file paths."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--functions_definition", default=FUN_PATH)
    parser.add_argument("--input", default=INP_PATH)
    parser.add_argument("--output", default=OUT_PATH)
    return parser.parse_args()


def load_functions(path: str) -> list[FunctionDefinition]:
    """Load and validate function definitions from a JSON file."""
    raw_data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [FunctionDefinition.model_validate(item) for item in raw_data]


def load_prompts(path: str) -> list[TestPrompt]:
    """Load and validate test prompts from a JSON file."""
    raw_data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [TestPrompt.model_validate(item) for item in raw_data]


def save_results(path: str, results: list[FunctionCallResult]) -> None:
    """Write validated function call results to a JSON file."""
    folder = Path(path).parent
    if not folder.exists():
        folder.mkdir(parents=True)

    data = [item.model_dump() for item in results]

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
