"""Constrained decoding engine for structured JSON function calling."""

from llm_sdk import Small_LLM_Model
import json
from pathlib import Path
from src.models import FunctionDefinition


class ConstrainedDecoder:
    """Generates valid function calls token by token using masking."""

    def __init__(self, model: Small_LLM_Model) -> None:
        """Initialize decoder with an LLM model."""
        self.model = model
        self.id_to_token: dict[int, str] = self.load_vocab()

    def load_vocab(self) -> dict[int, str]:
        """Map every token ID in the model vocabulary to its decoded text."""
        vocab_path = Path(self.model.get_path_to_vocab_file())
        raw_vocab: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        result = {}
        for token_id in raw_vocab.values():
            result[token_id] = self.model.decode([token_id])
        return result

    def encode(self, text: str) -> list[int]:
        """Encode a string into a flat list of token IDs."""
        return self.model.encode(text).tolist()[0]

    def build_prompt(
        self,
        user_prompt: str,
        functions: list[FunctionDefinition],
    ) -> str:
        """Build the instruction prompt listing available functions."""
        text = "Available functions:\n"

        for func in functions:
            params = ""
            for name, info in func.parameters.items():
                params += f"{name}: {info.type}, "
            params = params.rstrip(", ")

            text += f"- {func.name}({params}): {func.description}\n"

        text += f"\nUser request: {user_prompt}\n"
        text += 'JSON output: {"name": "'
        return text
    
    def choose_function(
        self,
        prompt: str,
        functions: list[FunctionDefinition],
    ) -> FunctionDefinition:
        """Select a valid function name using token-level masking."""
        func_map: dict[str, FunctionDefinition] = {}
        for func in functions:
            func_map[func.name] = func

        input_ids = self.encode(prompt)
        generated = ""

        while True:
            logits = self.model.get_logits_from_input_ids(input_ids)
            best_token_id = -1
            best_logit = float("-inf")

            for token_id, token_text in self.id_to_token.items():
                if generated in func_map and token_text.startswith('"'):
                    allowed = True
                else:
                    candidate = generated + token_text
                    allowed = False
                    for name in func_map:
                        if name.startswith(candidate):
                            allowed = True
                            break

                if allowed and logits[token_id] > best_logit:
                    best_logit = logits[token_id]
                    best_token_id = token_id

            chosen_text = self.id_to_token[best_token_id]
            if generated in func_map and chosen_text.startswith('"'):
                return func_map[generated]

            generated += chosen_text
            input_ids.append(best_token_id)
