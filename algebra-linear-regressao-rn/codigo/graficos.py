"""
Gráficos do projeto, com uma identidade visual simples inspirada no RN:
verde da bandeira, azul do mar potiguar, areia das dunas e o laranja do caju.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paleta "potiguar"
VERDE = "#1E6B45"    # bandeira do RN
MAR = "#1F6E8C"      # litoral potiguar
CAJU = "#D9622B"     # caju / pôr do sol no sertão
AREIA = "#E9DDBF"    # dunas
SAL = "#FBF8F1"      # salinas de Mossoró (fundo)
TEXTO = "#22302A"
CINZA = "#8C918A"

COR_ESTACAO = {"convencional": VERDE, "automatica": MAR}
ROTULO_ESTACAO = {"convencional": "Estação convencional (82591)",
                  "automatica": "Estação automática (A318)"}


def aplicar_estilo() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": CINZA,
        "axes.labelcolor": TEXTO,
        "axes.titlecolor": TEXTO,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#ECE7DA",
        "grid.linewidth": 0.8,
        "xtick.color": TEXTO,
        "ytick.color": TEXTO,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "font.family": "DejaVu Sans",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.axisbelow": True,
    })


def _novo(figsize=(8, 4.2)):
    aplicar_estilo()
    return plt.subplots(figsize=figsize)


def serie_anual(serie: pd.DataFrame, res_m1, res_m3):
    """Temperatura média anual + reta do M1 + tendência isolada pelo M3."""
    fig, ax = _novo()
    for est in ("convencional", "automatica"):
        g = serie[serie.estacao == est]
        ax.scatter(g["ano"], g["temp_media"], s=34, color=COR_ESTACAO[est],
                   label=ROTULO_ESTACAO[est], zorder=3, edgecolor="white", linewidth=0.6)
    anos = np.arange(serie["ano"].min(), serie["ano"].max() + 1)
    t = anos - 1970
    b = res_m1.beta
    ax.plot(anos, b[0] + b[1] * t, "--", color=CINZA, lw=1.4,
            label=f"M1 (só tempo): {b[1] * 10:+.2f} °C/década")
    b3 = res_m3.beta
    p_med = serie["chuva_100mm"].mean()
    for d, est in [(0, "convencional"), (1, "automatica")]:
        ax.plot(anos, b3[0] + b3[1] * t + b3[2] * p_med + b3[3] * d, color=COR_ESTACAO[est],
                lw=2, alpha=0.9,
                label=(f"M3 (tempo + chuva + estação): {b3[1] * 10:+.2f} °C/década" if d == 0 else None))
    ax.set_xlabel("Ano")
    ax.set_ylabel("Temperatura média anual (°C)")
    ax.set_title("Temperatura média anual em Mossoró/RN")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    return fig


def chuva_temperatura(serie: pd.DataFrame, res_m3):
    """Relação entre a chuva do ano e a temperatura média."""
    fig, ax = _novo((6.8, 4.2))
    for est in ("convencional", "automatica"):
        g = serie[serie.estacao == est]
        ax.scatter(g["chuva_mm"], g["temp_media"], s=34, color=COR_ESTACAO[est],
                   label=ROTULO_ESTACAO[est], zorder=3, edgecolor="white", linewidth=0.6)
    b = res_m3.beta
    t_med = serie["t"].mean()
    p = np.linspace(serie["chuva_100mm"].min(), serie["chuva_100mm"].max(), 50)
    if len(b) >= 4:  # M3: uma reta para cada estação (deslocadas por b3)
        for d, est in [(0, "convencional"), (1, "automatica")]:
            ax.plot(p * 100, b[0] + b[1] * t_med + b[2] * p + b[3] * d, color=COR_ESTACAO[est], lw=1.8)
    else:            # M2: uma única reta
        ax.plot(p * 100, b[0] + b[1] * t_med + b[2] * p, color=CAJU, lw=1.8)
    ax.set_xlabel("Chuva anual (mm)")
    ax.set_ylabel("Temperatura média anual (°C)")
    ax.set_title(f"Anos mais chuvosos são mais frescos ({b[2]:+.2f} °C a cada 100 mm)")
    ax.legend(loc="upper right")
    return fig


def residuos(serie: pd.DataFrame, res):
    """Resíduos do modelo ao longo do tempo (o que o modelo não explica)."""
    fig, ax = _novo((8, 3.4))
    e = res.residuos
    cores = [CAJU if v > 0 else MAR for v in e]
    ax.bar(serie["ano"], e, color=cores, width=0.8)
    s = res.erro_padrao_resid
    ax.axhspan(-2 * s, 2 * s, color=AREIA, alpha=0.45, zorder=0, label="faixa ±2 desvios")
    ax.axhline(0, color=TEXTO, lw=0.8)
    ax.set_xlabel("Ano")
    ax.set_ylabel("Resíduo (°C)")
    ax.set_title(f"Resíduos do modelo {res.codigo}")
    ax.legend(loc="upper left")
    return fig


def comparacao_modelos(resultados: dict):
    """Tendência estimada (°C/década) com intervalo de 95% em cada modelo."""
    fig, ax = _novo((7, 2.3))
    cods = list(resultados)
    for i, c in enumerate(cods):
        r = resultados[c]
        tend = r.beta[1] * 10
        inf, sup = r.ic95[1] * 10
        cor = CAJU if c == cods[-1] else CINZA
        ax.plot([inf, sup], [i, i], color=cor, lw=3, solid_capstyle="round")
        ax.scatter([tend], [i], color=cor, s=60, zorder=3)
        ax.text(sup + 0.03, i, f"{tend:+.2f} °C/década   R² = {r.r2:.2f}", va="center",
                fontsize=9, color=TEXTO)
    ax.axvline(0, color=TEXTO, lw=0.8)
    ax.set_yticks(range(len(cods)), [f"{c}" for c in cods])
    ax.set_ylim(len(cods) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color="#ECE7DA")
    lim = max(abs(resultados[c].ic95[1]).max() * 10 for c in cods)
    ax.set_xlim(-lim - 0.05, lim + 0.6)
    ax.set_xlabel("Tendência de temperatura (°C por década) e intervalo de 95%")
    ax.set_title("A conclusão muda conforme as colunas de X")
    return fig


def salvar(fig, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho)
    plt.close(fig)
    return caminho
