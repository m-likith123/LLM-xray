"""Tokenization utilities for LLM X-Ray."""

from __future__ import annotations

from typing import Any, Dict, List


def format_token_label(token: str) -> str:
    """Convert tokenizer subword markers into readable display labels."""
    if not token:
        return "<empty>"
    # Handle common GPT/Qwen BPE space and newline markers
    readable = token.replace("Ġ", "␣").replace("Ċ", "↵").replace(" ", "␣").replace("\n", "↵")
    return readable


def prepare_prompt_text(
    tokenizer: Any,
    prompt: str,
    use_chat_template: bool = False,
) -> str:
    """Format the user prompt, optionally applying the model's chat template."""
    if not use_chat_template:
        return prompt

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def tokenize_prompt(
    tokenizer: Any,
    prompt: str,
    use_chat_template: bool = False,
) -> Dict[str, Any]:
    """Tokenize a prompt and return token IDs, raw tokens, and display records."""
    formatted_prompt = prepare_prompt_text(
        tokenizer=tokenizer,
        prompt=prompt,
        use_chat_template=use_chat_template,
    )

    encoded = tokenizer(formatted_prompt, return_tensors="pt", add_special_tokens=False)
    input_ids_list: List[int] = encoded["input_ids"][0].tolist()

    # Fallback if formatted prompt produced no tokens
    if not input_ids_list and formatted_prompt:
        encoded = tokenizer(formatted_prompt, return_tensors="pt")
        input_ids_list = encoded["input_ids"][0].tolist()

    raw_tokens = tokenizer.convert_ids_to_tokens(input_ids_list)
    decoded_pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in input_ids_list]

    records: List[Dict[str, Any]] = []
    for idx, (tid, raw_tok, piece) in enumerate(zip(input_ids_list, raw_tokens, decoded_pieces)):
        records.append(
            {
                "index": idx,
                "token_id": tid,
                "raw_token": raw_tok,
                "decoded_token": piece,
                "display_token": format_token_label(piece if piece else raw_tok),
            }
        )

    return {
        "raw_prompt": prompt,
        "formatted_prompt": formatted_prompt,
        "encoded": encoded,
        "input_ids": input_ids_list,
        "raw_tokens": raw_tokens,
        "decoded_tokens": decoded_pieces,
        "display_tokens": [r["display_token"] for r in records],
        "records": records,
    }
