"""Plotly and PCA visualizations for LLM X-Ray."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA


def compute_vector_statistics(vectors: np.ndarray, token_labels: List[str], token_ids: List[int]) -> List[Dict[str, Any]]:
    """Compute summary statistics (min, max, mean, std, L2 norm) for each token vector."""
    stats_rows: List[Dict[str, Any]] = []
    for idx, (vec, label, tid) in enumerate(zip(vectors, token_labels, token_ids)):
        stats_rows.append(
            {
                "Index": idx,
                "Token": label,
                "Token ID": tid,
                "Dimension": int(vec.shape[0]),
                "Mean": round(float(np.mean(vec)), 6),
                "Std": round(float(np.std(vec)), 6),
                "Min": round(float(np.min(vec)), 6),
                "Max": round(float(np.max(vec)), 6),
                "L2 Norm": round(float(np.linalg.norm(vec)), 4),
            }
        )
    return stats_rows


def plot_embedding_values(
    vector: np.ndarray,
    token_label: str,
    num_dims: int = 64,
    title_prefix: str = "Input Embedding",
) -> go.Figure:
    """Plot the first N dimensions of a token's embedding vector."""
    dims_to_show = min(num_dims, vector.shape[0])
    vals = vector[:dims_to_show]
    colors = ["#3b82f6" if v >= 0 else "#ef4444" for v in vals]

    fig = go.Figure(
        data=[
            go.Bar(
                x=list(range(dims_to_show)),
                y=vals,
                marker_color=colors,
                hovertemplate="Dim %{x}<br>Value: %{y:.5f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=f"{title_prefix} Values — Token: '{token_label}' (first {dims_to_show} of {vector.shape[0]} dims)",
        xaxis_title="Embedding Dimension",
        yaxis_title="Value",
        height=340,
        margin=dict(l=40, r=20, t=50, b=40),
        template="plotly_dark",
    )
    return fig


def plot_pca_2d(
    vectors: np.ndarray,
    token_labels: List[str],
    title: str = "2D PCA Projection of Token Embeddings",
    color_by_index: bool = True,
) -> go.Figure:
    """Project high-dimensional vectors to 2D using PCA and plot with Plotly."""
    n_samples = vectors.shape[0]
    fig = go.Figure()

    if n_samples < 2:
        fig.add_annotation(
            text="At least 2 tokens are required for 2D PCA projection.<br>Enter a longer prompt to view PCA clustering.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14),
        )
        fig.update_layout(
            title=title,
            height=420,
            template="plotly_dark",
        )
        return fig

    pca = PCA(n_components=2)
    coords = pca.fit_transform(vectors)
    var_explained = np.nan_to_num(pca.explained_variance_ratio_ * 100.0, nan=0.0)

    # Keep labels readable with position index
    hover_texts = [f"#{i}: {lbl}" for i, lbl in enumerate(token_labels)]
    marker_colors = list(range(n_samples)) if color_by_index else "#38bdf8"

    fig.add_trace(
        go.Scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            mode="markers+text",
            text=token_labels,
            textposition="top center",
            hovertext=hover_texts,
            hovertemplate="%{hovertext}<br>PC1: %{x:.4f}<br>PC2: %{y:.4f}<extra></extra>",
            marker=dict(
                size=12,
                color=marker_colors,
                colorscale="Viridis",
                showscale=color_by_index,
                colorbar=dict(title="Token Pos") if color_by_index else None,
                line=dict(width=1, color="white"),
            ),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title=f"PC1 ({var_explained[0]:.1f}% variance)",
        yaxis_title=f"PC2 ({var_explained[1]:.1f}% variance)",
        height=440,
        margin=dict(l=40, r=20, t=55, b=40),
        template="plotly_dark",
    )
    return fig


def plot_multi_layer_pca(
    hidden_states: List[np.ndarray],
    token_labels: List[str],
    layer_indices: List[int],
) -> go.Figure:
    """Compare hidden state trajectories across selected Transformer layers (e.g. 1, 10, 20, 28) in 2D PCA."""
    fig = go.Figure()
    if not hidden_states or hidden_states[0].shape[0] < 2:
        fig.add_annotation(
            text="At least 2 tokens are required for multi-layer hidden-state PCA.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        fig.update_layout(title="Hidden States PCA Comparison", height=440, template="plotly_dark")
        return fig

    valid_layers = [l for l in layer_indices if 0 <= l < len(hidden_states)]
    if not valid_layers:
        return fig

    # Fit shared PCA across all selected layers so positions are directly comparable
    stacked = np.vstack([hidden_states[l] for l in valid_layers])
    pca = PCA(n_components=2)
    projected = pca.fit_transform(stacked)
    var_explained = np.nan_to_num(pca.explained_variance_ratio_ * 100.0, nan=0.0)

    n_tokens = len(token_labels)
    palette = ["#38bdf8", "#a855f7", "#f59e0b", "#10b981", "#ef4444", "#ec4899"]

    for idx, layer_idx in enumerate(valid_layers):
        start = idx * n_tokens
        end = start + n_tokens
        layer_coords = projected[start:end]
        layer_name = "Embeddings (Layer 0)" if layer_idx == 0 else f"Layer {layer_idx}"
        color = palette[idx % len(palette)]

        fig.add_trace(
            go.Scatter(
                x=layer_coords[:, 0],
                y=layer_coords[:, 1],
                mode="markers+text",
                name=layer_name,
                text=token_labels,
                textposition="top center",
                marker=dict(size=10, color=color, line=dict(width=1, color="white")),
                hovertemplate=f"{layer_name}<br>Token: %{{text}}<br>PC1: %{{x:.3f}}<br>PC2: %{{y:.3f}}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Hidden States Evolution Across Selected Layers (Shared 2D PCA)",
        xaxis_title=f"PC1 ({var_explained[0]:.1f}% variance)",
        yaxis_title=f"PC2 ({var_explained[1]:.1f}% variance)",
        height=470,
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_architecture_diagram(num_layers: int, selected_layer: int) -> go.Figure:
    """Visualize the Embeddings -> Layer 1..N -> Output stack highlighting the selected layer."""
    labels = ["Embeddings"] + [f"Layer {i}" for i in range(1, num_layers + 1)] + ["LM Head / Output"]
    y_positions = list(range(len(labels)))

    colors = []
    sizes = []
    for i in range(len(labels)):
        if i == 0:
            colors.append("#22c55e")
            sizes.append(16)
        elif i == len(labels) - 1:
            colors.append("#f59e0b")
            sizes.append(16)
        elif i == selected_layer:
            colors.append("#ef4444")
            sizes.append(20)
        else:
            colors.append("#3b82f6")
            sizes.append(11)

    fig = go.Figure()
    # Vertical connector line
    fig.add_trace(
        go.Scatter(
            x=[0] * len(labels),
            y=y_positions,
            mode="lines",
            line=dict(color="#475569", width=2),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    # Layer nodes
    fig.add_trace(
        go.Scatter(
            x=[0] * len(labels),
            y=y_positions,
            mode="markers+text",
            text=labels,
            textposition="middle right",
            marker=dict(color=colors, size=sizes, line=dict(width=1, color="white")),
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=f"Transformer Architecture Stack (Selected: Layer {selected_layer} of {num_layers})",
        xaxis=dict(visible=False, range=[-0.3, 1.8]),
        yaxis=dict(visible=False, autorange="reversed"),
        height=max(520, len(labels) * 18),
        margin=dict(l=20, r=20, t=50, b=20),
        template="plotly_dark",
    )
    return fig


def plot_layer_norms(hidden_states: List[np.ndarray], selected_layer: int) -> go.Figure:
    """Plot mean L2 norm and standard deviation of hidden states across all layers."""
    layer_names = ["Emb"] + [f"L{i}" for i in range(1, len(hidden_states))]
    mean_norms = [float(np.mean(np.linalg.norm(hs, axis=-1))) for hs in hidden_states]
    stds = [float(np.std(hs)) for hs in hidden_states]
    bar_colors = [
        "#ef4444" if i == selected_layer else ("#22c55e" if i == 0 else "#3b82f6")
        for i in range(len(hidden_states))
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=layer_names,
            y=mean_norms,
            name="Mean Token L2 Norm",
            marker_color=bar_colors,
            hovertemplate="%{x}<br>Mean L2 Norm: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=layer_names,
            y=stds,
            name="Activation Std",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#f59e0b", width=2),
        )
    )

    fig.update_layout(
        title="Hidden State Magnitude Across Transformer Layers",
        xaxis_title="Layer",
        yaxis=dict(title="Mean Token L2 Norm"),
        yaxis2=dict(title="Activation Std", overlaying="y", side="right"),
        height=380,
        margin=dict(l=40, r=50, t=50, b=40),
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_attention_heatmap(
    attention_matrix: np.ndarray,
    token_labels: List[str],
    layer_idx: int,
    head_label: str,
) -> go.Figure:
    """Plot a token-by-token attention heatmap with unique index positions."""
    n = len(token_labels)
    indices = list(range(n))
    indexed_labels = [f"{i}: {lbl}" for i, lbl in enumerate(token_labels)]

    fig = go.Figure(
        data=go.Heatmap(
            z=attention_matrix,
            x=indices,
            y=indices,
            colorscale="Viridis",
            zmin=0.0,
            zmax=float(np.max(attention_matrix)) if attention_matrix.size else 1.0,
            colorbar=dict(title="Weight"),
            customdata=np.array([[f"Query: {indexed_labels[r]}<br>Key: {indexed_labels[c]}" for c in range(n)] for r in range(n)]),
            hovertemplate="%{customdata}<br>Attention: %{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"Attention Heatmap — Layer {layer_idx}, {head_label}",
        xaxis=dict(
            title="Key Tokens (Attended To)",
            tickmode="array",
            tickvals=indices,
            ticktext=token_labels,
            tickangle=-35,
        ),
        yaxis=dict(
            title="Query Tokens (Attending From)",
            tickmode="array",
            tickvals=indices,
            ticktext=token_labels,
            autorange="reversed",
        ),
        height=max(440, min(720, 180 + n * 28)),
        margin=dict(l=70, r=30, t=55, b=80),
        template="plotly_dark",
    )
    return fig


def plot_top_probabilities(
    candidates: List[Dict[str, Any]],
    title: str = "Top Next-Token Predictions (Softmax Probabilities)",
) -> go.Figure:
    """Plot a horizontal bar chart of top predicted next tokens and their probabilities."""
    if not candidates:
        return go.Figure()

    ordered = list(reversed(candidates))
    indices = list(range(len(ordered)))
    labels = [f'"{c["display_token"]}" (ID {c["token_id"]})' for c in ordered]
    probs_pct = [c["probability"] * 100.0 for c in ordered]
    logits = [c["logit"] for c in ordered]

    fig = go.Figure(
        data=[
            go.Bar(
                x=probs_pct,
                y=indices,
                orientation="h",
                marker=dict(
                    color=probs_pct,
                    colorscale="Blues",
                ),
                text=[f"{p:.2f}%" for p in probs_pct],
                textposition="outside",
                customdata=list(zip(labels, logits)),
                hovertemplate="%{customdata[0]}<br>Probability: %{x:.2f}%<br>Logit: %{customdata[1]:.3f}<extra></extra>",
            )
        ]
    )

    fig.update_layout(
        title=title,
        xaxis=dict(title="Probability (%)", range=[0, max(probs_pct) * 1.22 if probs_pct else 100]),
        yaxis=dict(
            title="Candidate Token",
            tickmode="array",
            tickvals=indices,
            ticktext=labels,
        ),
        height=max(360, len(ordered) * 30 + 90),
        margin=dict(l=140, r=40, t=55, b=40),
        template="plotly_dark",
    )
    return fig
