"""Model loading and X-Ray inference capture for Qwen/Qwen2.5-1.5B-Instruct."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokenizer import format_token_label, tokenize_prompt

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def get_device_and_dtype() -> Tuple[torch.device, torch.dtype]:
    """Select the best available local device and compatible dtype."""
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


def load_model_and_tokenizer(model_name: str = MODEL_NAME) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load the Hugging Face tokenizer and causal LM with eager attention enabled."""
    device, dtype = get_device_and_dtype()
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
        "attn_implementation": "eager",
    }

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    except (TypeError, ValueError):
        # Fallback for older transformers versions that do not accept attn_implementation
        load_kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    model.to(device)
    model.eval()

    config = model.config
    num_params = sum(p.numel() for p in model.parameters())
    model_info = {
        "model_name": model_name,
        "device": str(device),
        "dtype": str(dtype),
        "num_parameters": num_params,
        "num_layers": int(getattr(config, "num_hidden_layers", 28)),
        "num_heads": int(getattr(config, "num_attention_heads", 12)),
        "hidden_size": int(getattr(config, "hidden_size", 1536)),
        "vocab_size": int(getattr(config, "vocab_size", len(tokenizer))),
    }
    return model, tokenizer, model_info


def _get_eos_token_ids(model: Any, tokenizer: Any) -> Set[int]:
    """Collect all EOS token IDs from model config and tokenizer."""
    eos_ids: Set[int] = set()
    for candidate in (
        getattr(model.config, "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if isinstance(candidate, int):
            eos_ids.add(candidate)
        elif isinstance(candidate, (list, tuple, set)):
            eos_ids.update(int(x) for x in candidate)
    return eos_ids


def _filter_and_sample_logits(
    raw_logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
) -> Tuple[int, torch.Tensor]:
    """Apply temperature, top-k, and top-p filtering, returning next token ID and raw probs."""
    logits_f32 = raw_logits.detach().to(torch.float32)
    base_probs = torch.softmax(logits_f32, dim=-1)

    if temperature <= 0.0:
        next_token_id = int(torch.argmax(logits_f32).item())
        return next_token_id, base_probs

    scaled_logits = logits_f32 / max(temperature, 1e-5)

    # Top-K filtering
    vocab_size = scaled_logits.shape[-1]
    if top_k > 0 and top_k < vocab_size:
        top_k_vals, _ = torch.topk(scaled_logits, top_k)
        k_cutoff = top_k_vals[-1]
        scaled_logits = torch.where(
            scaled_logits < k_cutoff,
            torch.full_like(scaled_logits, float("-inf")),
            scaled_logits,
        )

    # Top-P (nucleus) filtering
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_remove = cumulative_probs > top_p
        # Keep at least the highest-probability token
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False

        indices_to_remove = torch.zeros_like(scaled_logits, dtype=torch.bool)
        indices_to_remove.scatter_(0, sorted_indices, sorted_remove)
        scaled_logits = scaled_logits.masked_fill(indices_to_remove, float("-inf"))

    sampling_probs = torch.softmax(scaled_logits, dim=-1)
    # Guard against numerical edge cases
    if torch.isnan(sampling_probs).any() or sampling_probs.sum() <= 0:
        next_token_id = int(torch.argmax(logits_f32).item())
    else:
        next_token_id = int(torch.multinomial(sampling_probs, num_samples=1).item())

    return next_token_id, sampling_probs


def _extract_top_candidates(
    raw_logits: torch.Tensor,
    probs: torch.Tensor,
    tokenizer: Any,
    top_n: int = 15,
) -> List[Dict[str, Any]]:
    """Extract the top-N token candidates with logits and probabilities."""
    logits_f32 = raw_logits.detach().to(torch.float32)
    probs_f32 = probs.detach().to(torch.float32)

    top_probs, top_indices = torch.topk(probs_f32, k=min(top_n, probs_f32.shape[-1]))
    candidates: List[Dict[str, Any]] = []

    for prob_val, idx_val in zip(top_probs.tolist(), top_indices.tolist()):
        decoded = tokenizer.decode([idx_val], skip_special_tokens=False)
        candidates.append(
            {
                "token_id": idx_val,
                "token": decoded,
                "display_token": format_token_label(decoded),
                "logit": float(logits_f32[idx_val].item()),
                "probability": float(prob_val),
            }
        )
    return candidates


def run_xray_inference(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    use_chat_template: bool = True,
) -> Dict[str, Any]:
    """Run local LLM inference and capture internal embeddings, hidden states, attentions, logits, and generation steps."""
    start_time = time.perf_counter()
    device = next(model.parameters()).device

    token_data = tokenize_prompt(
        tokenizer=tokenizer,
        prompt=prompt,
        use_chat_template=use_chat_template,
    )
    input_ids = token_data["encoded"]["input_ids"].to(device)
    attention_mask = token_data["encoded"].get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    eos_ids = _get_eos_token_ids(model, tokenizer)

    with torch.no_grad():
        # 1. Input embeddings from the embedding lookup table
        embed_layer = model.get_input_embeddings()
        input_embeddings_tensor = embed_layer(input_ids)[0].detach().to(torch.float32).cpu()
        input_embeddings = input_embeddings_tensor.numpy()

        # 2. Full forward pass on prompt to capture hidden states, attentions, and first-token logits
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            output_attentions=True,
            use_cache=True,
        )

        # Hidden states: tuple of (1 + num_layers) tensors of shape (1, seq_len, hidden_size)
        hidden_states: List[np.ndarray] = []
        if outputs.hidden_states is not None:
            for hs in outputs.hidden_states:
                hidden_states.append(hs[0].detach().to(torch.float32).cpu().numpy())

        # Attentions: tuple of num_layers tensors of shape (1, num_heads, seq_len, seq_len)
        attentions: List[np.ndarray] = []
        if outputs.attentions is not None:
            for attn in outputs.attentions:
                if attn is not None:
                    attentions.append(attn[0].detach().to(torch.float32).cpu().numpy())

        past_key_values = outputs.past_key_values
        current_logits = outputs.logits[0, -1, :]

        # 3. Autoregressive token-by-token generation loop using KV cache
        generated_ids: List[int] = []
        generation_steps: List[Dict[str, Any]] = []
        cumulative_text = ""

        for step_idx in range(1, max_new_tokens + 1):
            raw_probs = torch.softmax(current_logits.detach().to(torch.float32), dim=-1)
            next_token_id, sampling_probs = _filter_and_sample_logits(
                raw_logits=current_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

            top_candidates = _extract_top_candidates(
                raw_logits=current_logits,
                probs=raw_probs,
                tokenizer=tokenizer,
                top_n=15,
            )

            chosen_prob = float(raw_probs[next_token_id].item())
            chosen_logit = float(current_logits[next_token_id].item())
            is_eos = next_token_id in eos_ids

            generated_ids.append(next_token_id)
            token_piece = tokenizer.decode([next_token_id], skip_special_tokens=False)
            cumulative_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

            generation_steps.append(
                {
                    "step": step_idx,
                    "token_id": next_token_id,
                    "token": token_piece,
                    "display_token": format_token_label(token_piece),
                    "logit": chosen_logit,
                    "probability": chosen_prob,
                    "sampling_probability": float(sampling_probs[next_token_id].item()),
                    "cumulative_text": cumulative_text,
                    "is_eos": is_eos,
                    "top_candidates": top_candidates,
                }
            )

            if is_eos:
                break

            # Advance one token with KV-cache
            next_input = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)],
                    dim=-1,
                )

            step_outputs = model(
                input_ids=next_input,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = step_outputs.past_key_values
            current_logits = step_outputs.logits[0, -1, :]

    elapsed = time.perf_counter() - start_time
    final_response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return {
        "prompt": prompt,
        "formatted_prompt": token_data["formatted_prompt"],
        "use_chat_template": use_chat_template,
        "token_records": token_data["records"],
        "input_ids": token_data["input_ids"],
        "display_tokens": token_data["display_tokens"],
        "input_embeddings": input_embeddings,
        "hidden_states": hidden_states,
        "attentions": attentions,
        "generation_steps": generation_steps,
        "generated_ids": generated_ids,
        "response": final_response,
        "inference_time_sec": elapsed,
    }