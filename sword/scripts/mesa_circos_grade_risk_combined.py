"""Combined 2-row MESA circos: row 1 = Grade 1/2/3, row 2 = LOW-risk/HIGH-risk.

Same fixed node positions across all panels (20 niches shared across all 5
subsets). Grades and Risk each have their OWN degree colorbar + edge-width
legend (no shared color or edge scale between the two groups).
"""
from __future__ import annotations
import os, json
import numpy as np, pandas as pd, networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
ANN  = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import apply_figure_style, NICHE_COLORS
import matplotlib.colors as mcolors
apply_figure_style()


def load(g, key):
    """key ∈ {'grade1','grade2','grade3','riskLOW','riskHIGH'}"""
    fname = f"mesa_circos_BRCA_{key}"
    cooc = pd.read_csv(f"{BASE}/data/{fname}_cooc.csv", index_col=0, header=[0, 1])
    freq = pd.read_csv(f"{BASE}/data/{fname}_freq.csv", index_col=0)
    return cooc.mean(axis=0).to_frame().T, freq.mean(axis=0).to_frame().T


def circos_on_ax(cooc_row, freq_row, ax, fixed_pos, degree_cmap, degree_norm,
                  threshold=0.05, edge_scaler=12, node_scaler=6000,
                  edge_alpha=0.55, label_font=8, ann=None):
    G = nx.Graph()
    for n in fixed_pos: G.add_node(n)
    for col in cooc_row.columns:
        a, b = col
        if a not in fixed_pos or b not in fixed_pos: continue
        w = cooc_row[col].values[0]
        if w >= threshold: G.add_edge(a, b, weight=w * edge_scaler, raw=w)
    degs = dict(G.degree())
    node_colors = [degree_cmap(degree_norm(degs[n])) for n in G]
    node_sizes  = [freq_row[n].values[0] * node_scaler if n in freq_row.columns
                   else 20 for n in G]
    nx.draw_networkx_nodes(G, pos=fixed_pos, node_size=node_sizes,
                            node_color=node_colors, ax=ax,
                            edgecolors="k", linewidths=0.6)
    # labels
    def _offset(p, off=0.42):
        out = {}
        for n, (x, y) in p.items():
            th = np.arctan2(y, x)
            r  = np.sqrt(x*x + y*y) * (1 + off)
            out[n] = (r * np.cos(th), r * np.sin(th))
        return out
    lp = _offset(fixed_pos, off=0.20)
    def _nk(name):
        try:
            return int(name.split("N")[1].split(":")[0])
        except Exception:
            return None
    # Nxx short labels, one draw call per node so we can color per-niche
    for name in G.nodes():
        nk = _nk(name)
        text = f"N{nk}"
        col = NICHE_COLORS[nk] if nk is not None else "black"
        x, y = lp[name]
        ax.text(x, y, text, ha="center", va="center",
                 fontsize=label_font, fontweight="bold",
                 family="Arial", color=col)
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

    KEYS_ROW = {
        "grade": [("grade1","BRCA Grade 1"),
                  ("grade2","BRCA Grade 2"),
                  ("grade3","BRCA Grade 3")],
        "risk":  [("riskLOW","BRCA LOW risk (Cox)"),
                  ("riskHIGH","BRCA HIGH risk (Cox)")],
    }
    data = {}
    for row_key, panels in KEYS_ROW.items():
        for key, title in panels:
            data[key] = load(row_key, key)

    # Fixed niche positions — use union of niches across ALL 5 panels
    all_n = None
    for key, (cooc, freq) in data.items():
        s = set(freq.columns)
        all_n = s if all_n is None else all_n & s
    all_n = sorted(all_n,
                   key=lambda n: int(n.split("N")[1].split(":")[0]))
    n = len(all_n)
    fixed_pos = {}
    for i, name in enumerate(all_n):
        th = 2 * np.pi * i / n + np.pi / 2
        fixed_pos[name] = (np.cos(th), np.sin(th))
    print(f"[combined] {n} niches shared across all 5 panels")

    # Compute per-row degree range (SEPARATE colorbars/edges for grade vs risk)
    def _degrees(cooc):
        G = nx.Graph()
        for name in all_n: G.add_node(name)
        for col in cooc.columns:
            a, b = col
            if a in fixed_pos and b in fixed_pos and cooc[col].values[0] >= 0.05:
                G.add_edge(a, b)
        return list(dict(G.degree()).values())

    grade_degs = []
    for key, _ in KEYS_ROW["grade"]:
        grade_degs.extend(_degrees(data[key][0]))
    risk_degs = []
    for key, _ in KEYS_ROW["risk"]:
        risk_degs.extend(_degrees(data[key][0]))
    print(f"[combined] grade degree range [{min(grade_degs)}, {max(grade_degs)}]")
    print(f"[combined] risk  degree range [{min(risk_degs)}, {max(risk_degs)}]")

    cmap_grade = plt.cm.coolwarm
    cmap_risk  = plt.cm.coolwarm
    # SAME norm for both — joint range across grade + risk (one shared colorbar)
    joint_vmin = min(min(grade_degs), min(risk_degs))
    joint_vmax = max(max(grade_degs), max(risk_degs))
    norm_grade = plt.Normalize(vmin=joint_vmin, vmax=joint_vmax)
    norm_risk  = norm_grade

    # SINGLE ROW · all 5 panels equal-sized. Compact layout — bigger circos per panel.
    fig, axes = plt.subplots(1, 5, figsize=(34, 13),
                              gridspec_kw={"wspace": 0.10})
    panel_specs = [
        (KEYS_ROW["grade"][0][0], KEYS_ROW["grade"][0][1], cmap_grade, norm_grade),
        (KEYS_ROW["grade"][1][0], KEYS_ROW["grade"][1][1], cmap_grade, norm_grade),
        (KEYS_ROW["grade"][2][0], KEYS_ROW["grade"][2][1], cmap_grade, norm_grade),
        (KEYS_ROW["risk"][0][0],  KEYS_ROW["risk"][0][1],  cmap_risk,  norm_risk),
        (KEYS_ROW["risk"][1][0],  KEYS_ROW["risk"][1][1],  cmap_risk,  norm_risk),
    ]
    for ax, (key, title, cmap, norm) in zip(axes, panel_specs):
        cooc, freq = data[key]
        G = circos_on_ax(cooc, freq, ax, fixed_pos, cmap, norm,
                          threshold=0.05, edge_scaler=17, node_scaler=8500,
                          edge_alpha=0.60, label_font=14, ann=ann)
        # tighter axis limits so the circle takes more of the panel area
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
        ax.set_title(f"{title}   ·   {G.number_of_edges()} interactions",
                      fontweight="bold", fontsize=17)

    # ONE shared colorbar to the right (grade + risk use same range)
    cb_ax = fig.add_axes([0.96, 0.35, 0.010, 0.30])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap_grade, norm=norm_grade),
                       cax=cb_ax)
    cb.set_label("# edges per node (degree)", fontsize=14)
    cb.ax.tick_params(labelsize=12)

    # Edge-width legend once (matches edge_scaler=15)
    for w in (0.10, 0.25, 0.50, 0.80):
        axes[-1].plot([np.nan],[np.nan], color="black", alpha=0.60,
                       linewidth=w*15, label=f"{w:.2f}")
    axes[-1].legend(loc="lower center", bbox_to_anchor=(-2.0, -0.03),
                     ncol=4, fontsize=13,
                     title="edge width · mean per-slide co-occurrence",
                     title_fontsize=14, frameon=True)

    fig.suptitle("MESA niche-niche spatial co-occurrence  ·  BRCA  "
                  "·  Grade 1 / 2 / 3  +  Cox-risk LOW / HIGH  "
                  "·  aligned niche positions",
                  fontweight="bold", y=0.98, fontsize=18)
    out = f"{BASE}/figures/mesa_circos_BRCA_grade_risk_combined"
    for ext in ("pdf","png","svg"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight",
                    dpi=200 if ext=="png" else None)
    print(f"[combined] wrote {out}.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()
