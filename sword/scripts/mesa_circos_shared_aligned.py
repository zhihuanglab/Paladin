"""1×3 aligned MESA circos: only niches SHARED across all 3 grades,
same circular positions in every panel, MESA default coolwarm-by-degree
node color for direct edge-count comparison.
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
from figure_style import apply_figure_style
apply_figure_style()


def load_cooc_freq(g):
    cooc = pd.read_csv(f"{BASE}/data/mesa_circos_BRCA_grade{g}_cooc.csv",
                        index_col=0, header=[0, 1])
    freq = pd.read_csv(f"{BASE}/data/mesa_circos_BRCA_grade{g}_freq.csv",
                        index_col=0)
    return cooc.mean(axis=0).to_frame().T, freq.mean(axis=0).to_frame().T


def circos_on_ax(cooc_row, freq_row, ax, fixed_pos, degree_cmap, degree_norm,
                  threshold=0.05, edge_scaler=12, node_scaler=6000,
                  edge_alpha=0.55, label_font=8):
    """Draw circos into ax. Uses fixed_pos so nodes are at same angles across
    all panels. Node color = MESA-default coolwarm(degree)."""
    G = nx.Graph()
    for n in fixed_pos:
        G.add_node(n)
    for col in cooc_row.columns:
        a, b = col
        if a not in fixed_pos or b not in fixed_pos:
            continue
        w = cooc_row[col].values[0]
        if w >= threshold:
            G.add_edge(a, b, weight=w * edge_scaler, raw=w)

    # degree-based color
    degs = dict(G.degree())
    node_colors = [degree_cmap(degree_norm(degs[n])) for n in G]
    node_sizes  = [freq_row[n].values[0] * node_scaler if n in freq_row.columns
                   else 20 for n in G]

    nx.draw_networkx_nodes(G, pos=fixed_pos, node_size=node_sizes,
                            node_color=node_colors, ax=ax,
                            edgecolors="k", linewidths=0.6)

    # labels offset outward
    def _offset(p, off=0.28):
        out = {}
        for n, (x, y) in p.items():
            th = np.arctan2(y, x)
            r  = np.sqrt(x*x + y*y) * (1 + off)
            out[n] = (r * np.cos(th), r * np.sin(th))
        return out
    lp = _offset(fixed_pos, off=0.42)
    # Build FULL labels from niche_id parsed out of column name "N22:..." →
    # look up full structural name from annotation JSON
    ann = json.load(open(ANN))["annotations"]
    def _full(name):
        try:
            nk = int(name.split("N")[1].split(":")[0])
            return f"N{nk}: {ann[str(nk)]['short']}"
        except Exception:
            return name
    nlabels = {n: f"{_full(n)}\n{freq_row[n].values[0]*100:.1f}%"
               if n in freq_row.columns else _full(n) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos=lp, labels=nlabels, ax=ax,
                             font_family="Arial", font_size=label_font)

    # curved edges
    cx, cy = np.mean([fixed_pos[n] for n in G.nodes()], axis=0)
    for a, b in G.edges():
        a1 = np.arctan2(fixed_pos[a][1]-cy, fixed_pos[a][0]-cx)
        a2 = np.arctan2(fixed_pos[b][1]-cy, fixed_pos[b][0]-cx)
        a1 = (a1 + np.pi) % (2*np.pi) - np.pi
        a2 = (a2 + np.pi) % (2*np.pi) - np.pi
        d = a2 - a1
        if d > np.pi: d -= 2*np.pi
        elif d < -np.pi: d += 2*np.pi
        rad = 0.2 * (np.pi - abs(d)) * (-1 if d > 0 else 1)
        nx.draw_networkx_edges(G, pos=fixed_pos, edgelist=[(a, b)],
                                edge_color="black", ax=ax,
                                width=[G[a][b]["weight"]],
                                alpha=edge_alpha,
                                arrows=True, arrowstyle="-", arrowsize=0,
                                connectionstyle=f"arc3,rad={rad}")
    ax.set_axis_off(); ax.set_aspect("equal")
    return G


def main():
    ann = json.load(open(ANN))["annotations"]
    label_by_niche = {int(k): f"N{int(k)}:{v['short'][:14]}"
                       for k, v in ann.items()}

    # Load all 3 grades
    grades = {g: load_cooc_freq(g) for g in (1, 2, 3)}

    # ------------------------------------------------------------
    # Find niches SHARED across all 3 grades (present in freq of all)
    # ------------------------------------------------------------
    all_niches = None
    for g, (cooc, freq) in grades.items():
        s = set(freq.columns)
        all_niches = s if all_niches is None else all_niches & s
    all_niches = sorted(all_niches,
                        key=lambda n: int(n.split("N")[1].split(":")[0]))
    print(f"[circos-shared] {len(all_niches)} niches shared across "
          f"all 3 grades: {all_niches}")

    # Fixed circular positions (angles in same order across panels)
    n = len(all_niches)
    fixed_pos = {}
    for i, name in enumerate(all_niches):
        th = 2 * np.pi * i / n + np.pi / 2   # start top
        fixed_pos[name] = (np.cos(th), np.sin(th))

    # Global degree range for consistent colormap across panels
    degs_all = []
    for g in (1, 2, 3):
        cooc, freq = grades[g]
        G_tmp = nx.Graph()
        for name in all_niches: G_tmp.add_node(name)
        for col in cooc.columns:
            a, b = col
            if a in fixed_pos and b in fixed_pos:
                if cooc[col].values[0] >= 0.05:
                    G_tmp.add_edge(a, b)
        degs_all.extend(dict(G_tmp.degree()).values())
    dmin, dmax = int(min(degs_all)), int(max(degs_all))
    print(f"[circos-shared] degree range across all 3 grades: [{dmin}, {dmax}]")
    cmap = plt.cm.coolwarm
    norm = plt.Normalize(vmin=dmin, vmax=dmax)

    # ------------------------------------------------------------
    # 1×3 panel
    # ------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(28, 10),
                              gridspec_kw={"wspace": 0.20})
    # expand the drawing area so long labels aren't clipped
    for ax in axes:
        ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.9, 1.9)
    edge_scaler = 12
    node_scaler = 4500
    for gi, g in enumerate((1, 2, 3)):
        cooc, freq = grades[g]
        G = circos_on_ax(cooc, freq, axes[gi], fixed_pos, cmap, norm,
                          threshold=0.05, edge_scaler=edge_scaler,
                          node_scaler=node_scaler, edge_alpha=0.55,
                          label_font=8)
        n_edges = G.number_of_edges()
        axes[gi].set_title(f"BRCA Grade {g}   ·   {n_edges} interactions",
                            fontweight="bold", fontsize=13)

    # shared edge-width legend
    for w in (0.10, 0.25, 0.50, 0.80):
        axes[-1].plot([np.nan], [np.nan], color="black", alpha=0.55,
                       linewidth=w * edge_scaler, label=f"{w:.2f}")
    axes[-1].legend(loc="lower center", bbox_to_anchor=(-1.0, -0.02),
                     ncol=4, fontsize=10,
                     title="edge width · mean per-slide co-occurrence",
                     frameon=True)

    # shared colorbar for degree
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cbar_ax = fig.add_axes([0.92, 0.30, 0.012, 0.40])
    cb = fig.colorbar(sm, cax=cbar_ax)
    cb.set_label("# edges per node  (degree)", fontsize=11)

    fig.suptitle(f"MESA niche-niche spatial co-occurrence · BRCA by grade · "
                  f"{n} niches shared across all 3 grades, aligned positions, "
                  f"node color = degree",
                  fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 0.9, 0.96])
    out = f"{BASE}/figures/mesa_circos_BRCA_grade_shared_aligned"
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight",
                    dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"wrote {out}.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()
