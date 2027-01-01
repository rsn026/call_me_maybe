"""CLI argument parsing and input loading utilities."""

import argparse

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
