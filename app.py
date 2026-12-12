"""Streamlit web interface for LLM X-Ray: Interactive Visualization of LLM Inference."""

from __future__ import annotations

import streamlit as st

from model import MODEL_NAME, load_model_and_tokenizer, run_xray_inference
from visualization import (
    compute_vector_statistics,
    plot_architecture_diagram,
    plot_attention_heatmap,
    plot_embedding_values,
    plot_layer_norms,
    plot_multi_layer_pca,
    plot_pca_2d,
    plot_top_probabilities,
)

st.set_page_config(
    page_title="LLM X-Ray | Qwen2.5-1.5B-Instruct",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Qwen/Qwen2.5-1.5B-Instruct locally (first run downloads ~3 GB)...")
def get_cached_model():
    """Load and cache the Hugging Face model and tokenizer across interactions."""
    return load_model_and_tokenizer(MODEL_NAME)


def _render_flow_banner(steps: list[str]) -> None:
    """Render a horizontal pipeline flow banner."""
    flow_html = " <span style='color:#64748b;font-weight:bold;'>→</span> ".join(
        f"<span style='background:#1e293b;border:1px solid #334155;padding:4px 10px;"
        f"border-radius:6px;font-size:0.85rem;color:#e2e8f0;'>{s}</span>"
        for s in steps
    )
    st.markdown(f"<div style='margin:6px 0 14px 0;line-height:2.2;'>{flow_html}</div>", unsafe_allow_html=True)


def main() -> None:
    # Header matching Final Interface specification
    col_title, col_badge = st.columns([3, 1])
    with col_title:
        st.title("🔬 LLM X-RAY")
        st.caption("Interactive Visualization of Local LLM Inference — Inspect every stage inside the Transformer.")
    with col_badge:
        st.markdown(
            f"""
            <div style="text-align:right;margin-top:16px;">
                <span style="background:#0f172a;border:1px solid #38bdf8;color:#38bdf8;
                padding:6px 12px;border-radius:8px;font-family:monospace;font-size:0.9rem;">
                {MODEL_NAME}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Load model & tokenizer
    try:
        model, tokenizer, model_info = get_cached_model()
    except Exception as exc:
        st.error(f"Failed to load `{MODEL_NAME}`: {exc}")
        st.info(
            "Make sure dependencies are installed (`pip install -r requirements.txt`) and you have "
            "internet access on the first run to download the model weights from Hugging Face."
        )
        st.stop()

    num_layers = model_info["num_layers"]
    num_heads = model_info["num_heads"]

    # Sidebar: Optional Controls (Section 6 of specification)
    with st.sidebar:
        st.header("⚙️ Controls")
        st.subheader("Generation Parameters")
        temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.7, step=0.05)
        top_k = st.slider("Top-K", min_value=1, max_value=100, value=50, step=1)
        top_p = st.slider("Top-P", min_value=0.1, max_value=1.0, value=0.9, step=0.05)
        max_new_tokens = st.slider("Maximum new tokens", min_value=5, max_value=256, value=40, step=5)

        use_chat_template = st.checkbox(
            "Use Instruct Chat Template",
            value=False,
            help=(
                "Off: feeds your exact prompt directly (great for inspecting tokens like 'What | is | AI | ?'). "
                "On: wraps the prompt in Qwen2.5's chat template for conversational assistant replies."
            ),
        )

        st.divider()
        st.subheader("X-Ray Inspection Controls")
        selected_layer = st.slider(
            "Transformer layer",
            min_value=1,
            max_value=num_layers,
            value=min(12, num_layers),
            step=1,
        )
        selected_head = st.slider(
            "Attention head",
            min_value=1,
            max_value=num_heads,
            value=min(4, num_heads),
            step=1,
        )

        st.divider()
        st.subheader("Model Specs")
        st.markdown(
            f"""
            - **Model:** `{model_info['model_name']}`
            - **Parameters:** {model_info['num_parameters'] / 1e9:.2f}B
            - **Transformer Layers:** {num_layers}
            - **Attention Heads:** {num_heads}
            - **Hidden Size:** {model_info['hidden_size']}
            - **Device:** `{model_info['device']}`
            """
        )

    # Prompt Input Area
    if "prompt_input" not in st.session_state:
        st.session_state["prompt_input"] = "Explain Machine Learning"

    st.markdown("#### Enter your prompt")
    ex_col1, ex_col2, _ = st.columns([1, 1, 3])
    if ex_col1.button("Example: Explain Machine Learning", use_container_width=True):
        st.session_state["prompt_input"] = "Explain Machine Learning"
    if ex_col2.button("Example: What is AI?", use_container_width=True):
        st.session_state["prompt_input"] = "What is AI?"

    prompt = st.text_area(
        "Enter your prompt",
        key="prompt_input",
        height=90,
        label_visibility="collapsed",
        placeholder="Explain Machine Learning",
    )

    gen_col, _ = st.columns([1, 4])
    generate_clicked = gen_col.button("🚀 Generate", type="primary", use_container_width=True)

    if generate_clicked:
        if not prompt.strip():
            st.warning("Please enter a prompt before generating.")
        else:
            with st.spinner("Running local inference & capturing X-Ray internals..."):
                result = run_xray_inference(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt.strip(),
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    use_chat_template=use_chat_template,
                )
                st.session_state["xray_result"] = result

    result = st.session_state.get("xray_result")

    # Navigation Tabs matching Section 5: Chat | Tokens | Embeddings | Attention | Layers | Logits | Generation
    tab_chat, tab_tokens, tab_embeddings, tab_attention, tab_layers, tab_logits, tab_generation = st.tabs(
        ["Chat", "Tokens", "Embeddings", "Attention", "Layers", "Logits", "Generation"]
    )

    if result is None:
        with tab_chat:
            _render_flow_banner(
                [
                    "Input",
                    "Tokenization",
                    "Token IDs",
                    "Embeddings",
                    "Transformer Layers",
                    "Attention",
                    "Logits",
                    "Probabilities",
                    "Next Token",
                    "Response",
                ]
            )
            st.info("Enter a prompt above and click **Generate** to run local inference and inspect every internal layer.")
        return

    display_tokens = result["display_tokens"]
    input_ids = result["input_ids"]
    token_records = result["token_records"]
    embeddings = result["input_embeddings"]
    hidden_states = result["hidden_states"]
    attentions = result["attentions"]
    generation_steps = result["generation_steps"]

    # ------------------------------------------------------------------
    # TAB 1: CHAT
    # ------------------------------------------------------------------
    with tab_chat:
        _render_flow_banner(
            [
                "Input",
                "Tokenization",
                "Token IDs",
                "Embeddings",
                "Transformer Layers",
                "Attention",
                "Logits",
                "Probabilities",
                "Next Token",
                "Response",
            ]
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Input Tokens", len(input_ids))
        m2.metric("Generated Tokens", len(generation_steps))
        m3.metric("Inference Time", f"{result['inference_time_sec']:.2f}s")
        m4.metric("Device", model_info["device"].upper())

        st.markdown("##### Prompt")
        st.code(result["prompt"], language=None)
        if result["use_chat_template"]:
            with st.expander("Formatted Instruct Prompt Sent to Model"):
                st.code(result["formatted_prompt"], language=None)

        st.markdown("##### Response")
        st.success(result["response"] if result["response"] else "(Empty response — EOS generated immediately)")

    # ------------------------------------------------------------------
    # TAB 2: TOKENS (Step 4)
    # ------------------------------------------------------------------
    with tab_tokens:
        st.subheader("Step 4 — Tokenization")
        _render_flow_banner(["Input", "Tokenizer", "Tokens", "Token IDs"])

        st.markdown("**Tokens:**")
        st.code(" | ".join(r["display_token"] for r in token_records), language=None)

        st.markdown("**Token IDs:**")
        st.code(" | ".join(str(r["token_id"]) for r in token_records), language=None)

        st.markdown("##### Token Breakdown Table")
        table_rows = [
            {
                "Position": r["index"],
                "Display Token": r["display_token"],
                "Decoded Piece": repr(r["decoded_token"]),
                "Raw BPE Token": repr(r["raw_token"]),
                "Token ID": r["token_id"],
            }
            for r in token_records
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: EMBEDDINGS (Step 5)
    # ------------------------------------------------------------------
    with tab_embeddings:
        st.subheader("Step 5 — Input Embeddings")
        _render_flow_banner(["Token", "Token ID", "Embedding Vector"])

        e1, e2 = st.columns(2)
        e1.metric("Number of Tokens", embeddings.shape[0])
        e2.metric("Embedding Dimension", embeddings.shape[1])

        # Vector statistics across all prompt tokens
        st.markdown("##### Vector Statistics")
        emb_stats = compute_vector_statistics(embeddings, display_tokens, input_ids)
        st.dataframe(emb_stats, use_container_width=True, hide_index=True)

        # Inspect single token's vector values
        st.markdown("##### Inspect Token Embedding Vector Values")
        sel_col1, sel_col2 = st.columns([2, 1])
        token_options = [f"#{i}: '{tok}' (ID {tid})" for i, (tok, tid) in enumerate(zip(display_tokens, input_ids))]
        chosen_tok_idx = sel_col1.selectbox(
            "Select token to inspect",
            options=list(range(len(token_options))),
            format_func=lambda idx: token_options[idx],
        )
        dims_to_plot = sel_col2.slider("Dimensions to show", min_value=16, max_value=256, value=64, step=16)

        selected_vec = embeddings[chosen_tok_idx]
        st.plotly_chart(
            plot_embedding_values(selected_vec, display_tokens[chosen_tok_idx], num_dims=dims_to_plot),
            use_container_width=True,
        )
        with st.expander("Raw Embedding Vector Slice (first 32 values)"):
            st.write([round(float(x), 6) for x in selected_vec[:32]])

        # 2D PCA Visualization
        st.markdown("##### 2D PCA Embedding Visualization")
        st.plotly_chart(
            plot_pca_2d(embeddings, display_tokens, title="2D PCA Projection of Input Embeddings"),
            use_container_width=True,
        )

    # ------------------------------------------------------------------
    # TAB 4: ATTENTION (Step 7)
    # ------------------------------------------------------------------
    with tab_attention:
        st.subheader("Step 7 — Attention Visualization")
        if not attentions:
            st.warning(
                "Attention weights were not returned by the model backend. Ensure `attn_implementation='eager'` is supported."
            )
        else:
            ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 1])
            ctrl1.metric("Active Layer (sidebar)", f"Layer {selected_layer} / {len(attentions)}")
            avg_heads = ctrl3.checkbox("Average across all heads", value=False)
            head_label = "Mean Across All Heads" if avg_heads else f"Head {selected_head} / {num_heads}"
            ctrl2.metric("Active Head", head_label)

            layer_attn = attentions[selected_layer - 1]  # shape: (num_heads, seq_len, seq_len)
            if avg_heads:
                attn_matrix = layer_attn.mean(axis=0)
            else:
                attn_matrix = layer_attn[selected_head - 1]

            st.plotly_chart(
                plot_attention_heatmap(
                    attention_matrix=attn_matrix,
                    token_labels=display_tokens,
                    layer_idx=selected_layer,
                    head_label=head_label,
                ),
                use_container_width=True,
            )
            st.caption(
                "Each row (Query) shows how much attention that token pays to previous Key tokens. "
                "Decoder-only LLMs apply a causal mask, so upper-right future positions remain zero."
            )

    # ------------------------------------------------------------------
    # TAB 5: LAYERS & HIDDEN STATES (Steps 6 & 8)
    # ------------------------------------------------------------------
    with tab_layers:
        st.subheader("Steps 6 & 8 — Transformer Architecture & Hidden States")
        _render_flow_banner(["Embeddings", "Layer 1", "Layer 2", "...", f"Layer {num_layers}", "Output"])

        arch_col, detail_col = st.columns([1, 2])
        with arch_col:
            st.plotly_chart(
                plot_architecture_diagram(num_layers=num_layers, selected_layer=selected_layer),
                use_container_width=True,
            )

        with detail_col:
            if not hidden_states:
                st.warning("Hidden states were not captured.")
            else:
                st.plotly_chart(
                    plot_layer_norms(hidden_states=hidden_states, selected_layer=selected_layer),
                    use_container_width=True,
                )

                sel_hs = hidden_states[selected_layer]
                st.markdown(f"##### Hidden State Statistics — Layer {selected_layer} (shape: {sel_hs.shape})")
                hs_stats = compute_vector_statistics(sel_hs, display_tokens, input_ids)
                st.dataframe(hs_stats, use_container_width=True, hide_index=True)

                st.plotly_chart(
                    plot_pca_2d(
                        sel_hs,
                        display_tokens,
                        title=f"2D PCA of Hidden States — Layer {selected_layer}",
                    ),
                    use_container_width=True,
                )

        if hidden_states:
            st.markdown("##### Compare Hidden States Across Milestone Layers (Step 8)")
            default_milestones = [l for l in [1, 10, 20, num_layers] if l <= num_layers]
            chosen_layers = st.multiselect(
                "Select layers to compare in shared 2D PCA space",
                options=list(range(0, num_layers + 1)),
                default=default_milestones,
                format_func=lambda l: "Embeddings (0)" if l == 0 else f"Layer {l}",
            )
            if chosen_layers:
                st.plotly_chart(
                    plot_multi_layer_pca(hidden_states, display_tokens, chosen_layers),
                    use_container_width=True,
                )

    # ------------------------------------------------------------------
    # TAB 6: LOGITS & PROBABILITIES (Step 9)
    # ------------------------------------------------------------------
    with tab_logits:
        st.subheader("Step 9 — Logits & Probabilities")
        _render_flow_banner(["Hidden State", "LM Head", "Logits", "Softmax", "Probabilities"])

        if not generation_steps:
            st.info("No generation steps recorded.")
        else:
            if len(generation_steps) > 1:
                step_num = st.slider(
                    "Inspect next-token prediction at generation step",
                    min_value=1,
                    max_value=len(generation_steps),
                    value=1,
                    step=1,
                )
            else:
                step_num = 1

            step_info = generation_steps[step_num - 1]
            top_candidates = step_info["top_candidates"]

            c1, c2, c3 = st.columns(3)
            c1.metric("Generation Step", f"Step {step_num} / {len(generation_steps)}")
            c2.metric("Chosen Token", f"'{step_info['display_token']}'")
            c3.metric("Chosen Probability", f"{step_info['probability'] * 100:.2f}%")

            st.plotly_chart(
                plot_top_probabilities(
                    top_candidates,
                    title=f"Top {len(top_candidates)} Next-Token Predictions at Step {step_num}",
                ),
                use_container_width=True,
            )

            st.markdown("##### Top Predictions Table")
            pred_rows = [
                {
                    "Rank": idx + 1,
                    "Token": repr(c["token"]),
                    "Display": c["display_token"],
                    "Token ID": c["token_id"],
                    "Logit": round(c["logit"], 4),
                    "Probability (%)": round(c["probability"] * 100.0, 2),
                }
                for idx, c in enumerate(top_candidates)
            ]
            st.dataframe(pred_rows, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 7: GENERATION (Step 10)
    # ------------------------------------------------------------------
    with tab_generation:
        st.subheader("Step 10 — Token-by-Token Generation")
        _render_flow_banner(["Prompt", "Token 1", "Token 2", "Token 3", "...", "Final Response"])

        if not generation_steps:
            st.info("No tokens were generated.")
        else:
            st.markdown("##### Progressive Generation Trace")
            trace_lines = [f"Prompt: {result['prompt']}", ""]
            for s in generation_steps:
                if s["is_eos"] and not s["cumulative_text"]:
                    trace_lines.append(f"Step {s['step']:>2}: → <EOS>")
                else:
                    suffix = "  [<EOS>]" if s["is_eos"] else ""
                    trace_lines.append(f"Step {s['step']:>2}: → {s['cumulative_text']}{suffix}")
            st.code("\n".join(trace_lines), language=None)

            if len(generation_steps) > 1:
                replay_step = st.slider(
                    "Replay up to step",
                    min_value=1,
                    max_value=len(generation_steps),
                    value=len(generation_steps),
                    step=1,
                )
            else:
                replay_step = 1

            st.markdown(f"**Response at Step {replay_step}:**")
            st.info(generation_steps[replay_step - 1]["cumulative_text"] or "(EOS)")

            st.markdown("##### Step-by-Step Token Log")
            step_rows = [
                {
                    "Step": s["step"],
                    "Chosen Token": s["display_token"],
                    "Raw Token": repr(s["token"]),
                    "Token ID": s["token_id"],
                    "Probability (%)": round(s["probability"] * 100.0, 2),
                    "Logit": round(s["logit"], 4),
                    "Cumulative Text": s["cumulative_text"],
                }
                for s in generation_steps
            ]
            st.dataframe(step_rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
