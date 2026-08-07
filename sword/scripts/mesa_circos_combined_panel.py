"""Combined 1×3 panel of MESA circos (Grade 1 / 2 / 3), thinner edges.

Uses the co-occurrence + freq CSVs already produced by mesa_circos_by_grade.py.
Reimplements create_circos_plot to accept an ax (so we can grid 3 panels
into one figure) and to expose thinner edge widths.
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
ANN  = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import NICHE_COLORS, apply_figure_style
apply_figure_style()


def load_cooc_freq(g):
    cooc = pd.read_csv(f"{BASE}/data/mesa_circos_BRCA_grade{g}_cooc.csv",
                        index_col=0, header=[0, 1])
    freq = pd.read_csv(f"{BASE}/data/mesa_circos_BRCA_grade{g}_freq.csv",
                        index_col=0)
    # aggregate across slides: MEAN per pair / MEAN per niche
    cooc_mean = cooc.mean(axis=0).to_frame().T   # 1-row df (matches original)
    freq_mean = freq.mean(axis=0).to_frame().T
    return cooc_mean, freq_mean


def circos_on_ax(df, cell_type_colors_hex, cell_abundance, ax,
                  threshold=0.05, edge_scaler=12, node_scaler=6000,
                  edge_alpha=0.55, label_font=8, node_label_pct=True):
    """Same layout as MESA create_circos_plot but plots into `ax`, with tunable
    edge_scaler (default 12, much thinner than MESA's 42) + node_scaler."""
    G = nx.Graph()
    for col in df.columns:
        a, b = col
        G.add_node(a, color=cell_type_colors_hex.get(a, "#888"))
        G.add_node(b, color=cell_type_colors_hex.get(b, "#888"))
        w = df[col].values[0]
        if w >= threshold:
            G.add_edge(a, b, weight=w * edge_scaler, raw=w)
    pos = nx.circular_layout(G, scale=1)
    node_colors = [G.nodes[n]["color"] for n in G]
    node_sizes  = [cell_abundance[n].values[0] * node_scaler for n in G]

    nx.draw_networkx_nodes(G, pos=pos, node_size=node_sizes,
                            node_color=node_colors, ax=ax, margins=[0.35, 0.35])

    # labels with offset
    def _offset(p, off=0.32):
        out = {}
        for n, (x, y) in p.items():
            th = np.arctan2(y, x)
            r  = np.sqrt(x*x + y*y) * (1 + off)
            out[n] = (r * np.cos(th), r * np.sin(th))
        return out
    lp = _offset(pos, off=0.32)
    if node_label_pct:
        nlabels = {n: f"{n}\n{cell_abundance[n].values[0]*100:.1f}%"
                    for n in G.nodes()}
    else:
        nlabels = {n: n for n in G.nodes()}
    nx.draw_networkx_labels(G, pos=lp, labels=nlabels, ax=ax,
                             font_family="Arial", font_size=label_font)

    # curved edges
    cx, cy = np.mean([pos[n] for n in G.nodes()], axis=0)
    for a, b in G.edges():
        a1 = np.arctan2(pos[a][1]-cy, pos[a][0]-cx)
        a2 = np.arctan2(pos[b][1]-cy, pos[b][0]-cx)
        a1 = (a1 + np.pi) % (2*np.pi) - np.pi
        a2 = (a2 + np.pi) % (2*np.pi) - np.pi
        d = a2 - a1
        if d > np.pi: d -= 2*np.pi
        elif d < -np.pi: d += 2*np.pi
        rad = 0.2 * (np.pi - abs(d)) * (-1 if d > 0 else 1)
        nx.draw_networkx_edges(G, pos=pos, edgelist=[(a, b)],
                                edge_color="black", ax=ax,
                                width=[G[a][b]["weight"]],
                                alpha=edge_alpha,
                                arrows=True, arrowstyle="-", arrowsize=0,
                                connectionstyle=f"arc3,rad={rad}")
    ax.set_axis_off()
    ax.set_aspect("equal")
    return G


def main():
    ann = json.load(open(ANN))["annotations"]
    niche_short = {int(k): v["short"] for k, v in ann.items()}
    # color per label key (must match column labels used in cooc / freq)
    label_by_niche = {k: f"N{k}:{niche_short[k][:14]}" for k in range(24)}
    color_hex = {label_by_niche[k]: mcolors.to_hex(NICHE_COLORS[k])
                  for k in range(24)}

    # ------------------------------------------------------------
    # Combined 1×3 panel
    # ------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(24, 8),
                              gridspec_kw={"wspace": 0.12})
    edge_scaler = 12   # was 42 in MESA default → far thinner
    node_scaler = 4500
    for gi, g in enumerate((1, 2, 3)):
        cooc, freq = load_cooc_freq(g)
        G = circos_on_ax(cooc, color_hex, freq, axes[gi],
                          threshold=0.05, edge_scaler=edge_scaler,
                          node_scaler=node_scaler, edge_alpha=0.55,
                          label_font=8)
        n_edges = G.number_of_edges()
        axes[gi].set_title(f"BRCA Grade {g}   ·   {n_edges} edges "
                            f"(threshold={0.05})",
                            fontweight="bold", fontsize=13)

    # shared edge-width legend at bottom
    for w in (0.10, 0.25, 0.50, 0.80):
        axes[-1].plot([np.nan], [np.nan], color="black", alpha=0.55,
                       linewidth=w * edge_scaler, label=f"{w:.2f}")
    lg = axes[-1].legend(loc="lower center", bbox_to_anchor=(-1.0, -0.02),
                          ncol=4, fontsize=10,
                          title="edge width key · co-occurrence frequency",
                          frameon=True)

    fig.suptitle("MESA niche-niche spatial co-occurrence · BRCA · by Nottingham grade",
                  fontweight="bold", y=0.99)
    plt.tight_layout()
    out = f"{BASE}/figures/mesa_circos_BRCA_grade_1x3"
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight",
                    dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"wrote {out}.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()
