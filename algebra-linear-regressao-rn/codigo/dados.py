"""
Leitura e preparação dos dados de Mossoró/RN (INMET).

Duas estações do INMET em Mossoró são usadas:
  - 82591 (convencional), 1970-2008: temperatura média compensada diária;
  - A318  (automática),  2007-2023: média diária das leituras horárias.

A partir dos dados diários, monta-se uma série anual com a temperatura
média do ano e a chuva anual. Um ano só entra na análise se tiver dados
suficientes (padrão: pelo menos 300 dias com temperatura e 300 com chuva).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = RAIZ / "dados"
ANO_BASE = 1970  # t = ano - 1970 (centraliza a variável tempo)

ESTACOES = {
    "convencional": {
        "arquivo": "mossoro_82591_convencional_diario.csv",
        "codigo": "82591",
        "automatica": 0,
    },
    "automatica": {
        "arquivo": "mossoro_A318_automatica_diario.csv",
        "codigo": "A318",
        "automatica": 1,
    },
}


def carregar_diarios() -> pd.DataFrame:
    """Lê os dois arquivos diários e junta numa tabela só, com a coluna 'estacao'."""
    partes = []
    for nome, info in ESTACOES.items():
        d = pd.read_csv(PASTA_DADOS / "brutos" / info["arquivo"], parse_dates=["data"])
        d["estacao"] = nome
        partes.append(d)
    return pd.concat(partes, ignore_index=True)


def montar_serie_anual(min_dias: int = 300, diarios: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Agrega os dados diários por ano e estação e aplica o critério de completude.

    - temp_media: média das temperaturas médias diárias do ano (°C);
    - chuva_mm:   chuva anual estimada = média diária x 365 (corrige dias faltantes);
    - quando as duas estações têm o mesmo ano válido, fica a convencional.
    """
    d = carregar_diarios() if diarios is None else diarios.copy()
    d["ano"] = d["data"].dt.year
    g = (d.groupby(["ano", "estacao"])
           .agg(dias_temp=("temp_media", "count"),
                dias_chuva=("chuva_mm", "count"),
                temp_media=("temp_media", "mean"),
                chuva_media_dia=("chuva_mm", "mean"))
           .reset_index())
    g = g[(g["dias_temp"] >= min_dias) & (g["dias_chuva"] >= min_dias)].copy()
    g["prioridade"] = g["estacao"].map({"convencional": 0, "automatica": 1})
    g = g.sort_values(["ano", "prioridade"]).drop_duplicates("ano", keep="first")

    g["chuva_mm"] = g["chuva_media_dia"] * 365
    g["t"] = g["ano"] - ANO_BASE
    g["chuva_100mm"] = g["chuva_mm"] / 100
    g["automatica"] = g["estacao"].map(lambda e: ESTACOES[e]["automatica"])
    colunas = ["ano", "t", "temp_media", "chuva_mm", "chuva_100mm",
               "estacao", "automatica", "dias_temp", "dias_chuva"]
    return g[colunas].reset_index(drop=True)


def sobreposicao_estacoes(diarios: pd.DataFrame | None = None) -> dict:
    """Compara as duas estações nos dias em que ambas mediram (2007-2008)."""
    d = carregar_diarios() if diarios is None else diarios
    c = d[d.estacao == "convencional"][["data", "temp_media"]]
    a = d[d.estacao == "automatica"][["data", "temp_media"]]
    m = c.merge(a, on="data", suffixes=("_conv", "_auto")).dropna()
    dif = m["temp_media_auto"] - m["temp_media_conv"]
    return {
        "dias": int(len(m)),
        "inicio": m["data"].min().date().isoformat(),
        "fim": m["data"].max().date().isoformat(),
        "diferenca_media": float(dif.mean()),
    }


def exemplo_manual(anos=(2003, 2004, 2005, 2006, 2007), casas: int = 2) -> pd.DataFrame:
    """Recorte pequeno (5 anos) usado na resolução à mão do artigo."""
    s = montar_serie_anual()
    e = s[s["ano"].isin(anos)][["ano", "temp_media"]].copy()
    e["t"] = e["ano"] - anos[0]
    e["temp_media"] = e["temp_media"].round(casas)
    return e.reset_index(drop=True)
