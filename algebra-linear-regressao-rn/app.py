"""
Interface do projeto (Streamlit).

Executar a partir da raiz do repositório:
    streamlit run app.py

Fica na raiz para facilitar o deploy no Streamlit Community Cloud
(Main file path: app.py). Os módulos de cálculo continuam em codigo/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "codigo"))

import algebra as al  # noqa: E402
import dados  # noqa: E402
import graficos as gr  # noqa: E402
import modelo  # noqa: E402

st.set_page_config(page_title="Mossoró está esquentando?", page_icon="☀️", layout="wide")

# ---------------------------------------------------------------------------
# Estilo: minimalista, com as cores do RN
# ---------------------------------------------------------------------------
st.markdown(f"""
<style>
  .block-container {{ padding-top: 3.6rem; max-width: 1180px; }}
  .titulo::before {{ content: ""; display: block; height: 6px; border-radius: 3px; margin-bottom: 14px;
            background: linear-gradient(90deg, {gr.VERDE} 0 45%, {gr.AREIA} 45% 70%, {gr.MAR} 70% 88%, {gr.CAJU} 88% 100%); }}
  .titulo {{ font-size: 2.1rem; font-weight: 700; color: {gr.TEXTO}; line-height: 1.15; margin: 0; }}
  .sub {{ color: {gr.CINZA}; font-size: 1rem; margin: .35rem 0 1.4rem 0; }}
  .cartao {{ background: #FFFFFF; border: 1px solid #ECE4D2; border-radius: 12px; padding: 14px 16px; }}
  .cartao .rot {{ color: {gr.CINZA}; font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; }}
  .cartao .val {{ color: {gr.TEXTO}; font-size: 1.65rem; font-weight: 700; margin-top: 2px; }}
  .cartao .det {{ color: {gr.CINZA}; font-size: .8rem; }}
  .destaque {{ border-left: 4px solid {gr.CAJU}; background: #FFFFFF; padding: 12px 16px;
               border-radius: 0 10px 10px 0; margin: 1rem 0; color: {gr.TEXTO}; }}
  .passo {{ font-family: ui-monospace, monospace; font-size: .85rem; color: {gr.VERDE}; margin-top: .6rem; }}
  div[data-testid="stTabs"] button p {{ font-size: .95rem; }}
</style>
""", unsafe_allow_html=True)


def br(x: float, casas: int = 2, sinal: bool = False) -> str:
    """Formata número no padrão brasileiro (vírgula decimal)."""
    s = f"{x:+.{casas}f}" if sinal else f"{x:.{casas}f}"
    return s.replace(".", ",")


def cartao(rotulo: str, valor: str, detalhe: str = "") -> str:
    return f'<div class="cartao"><div class="rot">{rotulo}</div><div class="val">{valor}</div><div class="det">{detalhe}</div></div>'


def matriz_df(M: np.ndarray, colunas=None, casas: int = 4) -> pd.DataFrame:
    M = np.atleast_2d(M)
    return pd.DataFrame(np.round(M, casas), columns=colunas)


@st.cache_data
def carregar():
    return dados.carregar_diarios()


diarios = carregar()

# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Ajustes")
    min_dias = st.slider("Dias com dados exigidos por ano", 250, 360, 300, 5,
                         help="Um ano só entra na análise se tiver pelo menos esse número de dias medidos.")
    serie_total = dados.montar_serie_anual(min_dias=min_dias, diarios=diarios)
    a0, a1 = int(serie_total.ano.min()), int(serie_total.ano.max())
    periodo = st.slider("Período analisado", a0, a1, (a0, a1))
    st.markdown("---")
    st.caption("Dados: INMET — estações 82591 (convencional) e A318 (automática), Mossoró/RN.")
    st.caption("Todas as contas de mínimos quadrados são feitas por funções próprias "
               "(transposta, produto, eliminação de Gauss).")

serie = serie_total[(serie_total.ano >= periodo[0]) & (serie_total.ano <= periodo[1])].reset_index(drop=True)

res = {}
avisos = []
for cod in modelo.MODELOS:
    try:
        if cod == "M3" and serie["automatica"].nunique() < 2:
            raise np.linalg.LinAlgError
        res[cod] = modelo.ajustar(serie, cod)
    except np.linalg.LinAlgError:
        avisos.append(cod)

# ---------------------------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------------------------
st.markdown(f'<div class="titulo">Mossoró está esquentando?</div>'
            f'<div class="sub">Regressão linear por mínimos quadrados com dados do INMET · '
            f'{len(serie)} anos entre {periodo[0]} e {periodo[1]} · Mossoró/RN</div>', unsafe_allow_html=True)

if len(serie) < 6:
    st.warning("Poucos anos no período escolhido. Amplie o período ou reduza o número de dias exigidos.")
    st.stop()
if avisos:
    st.info("O modelo M3 precisa de anos das duas estações (antes e depois de 2008). "
            "Amplie o período para vê-lo.")

principal = res.get("M3", res["M2"])

aba_resumo, aba_modelos, aba_matrizes, aba_passo, aba_sim, aba_dados = st.tabs(
    ["Resumo", "Modelos", "Matrizes", "Passo a passo", "Simulador", "Dados"])

# ---------------------------------------------------------------------------
with aba_resumo:
    b = principal.beta
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(cartao("Tendência", f"{br(b[1] * 10, 2, True)} °C", f"por década ({principal.codigo})"), unsafe_allow_html=True)
    c2.markdown(cartao("Efeito da chuva", f"{br(b[2], 2, True)} °C", "a cada 100 mm a mais no ano"), unsafe_allow_html=True)
    c3.markdown(cartao("Variação explicada", f"{br(principal.r2 * 100, 0)}%", "R² do modelo"), unsafe_allow_html=True)
    c4.markdown(cartao("Anos analisados", f"{len(serie)}", f"{periodo[0]}–{periodo[1]}"), unsafe_allow_html=True)

    p_tend = principal.valor_p[1]
    if p_tend < 0.05 and b[1] > 0:
        frase = (f"Considerando a chuva de cada ano e a troca de equipamento em 2008, a temperatura média de "
                 f"Mossoró subiu cerca de <b>{br(b[1] * 10)} °C por década</b> "
                 f"(intervalo de 95%: {br(principal.ic95[1, 0] * 10)} a {br(principal.ic95[1, 1] * 10)} °C).")
    else:
        frase = ("Com as colunas e o período escolhidos, a tendência não é estatisticamente diferente de zero "
                 f"(p = {br(p_tend, 3)}).")
    st.markdown(f'<div class="destaque">{frase}</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns([1.25, 1])
    with col_a:
        if "M3" in res:
            st.pyplot(gr.serie_anual(serie, res["M1"], res["M3"]), width="stretch")
        else:
            st.pyplot(gr.residuos(serie, principal), width="stretch")
    with col_b:
        st.pyplot(gr.chuva_temperatura(serie, principal), width="stretch")
    with st.expander("Como ler estes gráficos", expanded=True):
        st.markdown(
            "- Cada ponto é a temperatura média de um ano.\n"
            "- **M1** usa só o tempo e quase não vê tendência.\n"
            "- **M3** acrescenta a chuva e a troca de estação (a automática marca cerca de 1 °C a menos). "
            "Separando esses efeitos, a tendência de aquecimento aparece.\n"
            "- Anos secos, como 1983 e 1998, estão entre os mais quentes da série.")

# ---------------------------------------------------------------------------
with aba_modelos:
    linhas = []
    for cod, r in res.items():
        linhas.append({"Modelo": cod, "Equação": modelo.MODELOS[cod]["descricao"],
                       "Tendência (°C/década)": round(r.beta[1] * 10, 3),
                       "IC 95%": f"{r.ic95[1, 0] * 10:+.2f} a {r.ic95[1, 1] * 10:+.2f}",
                       "R²": round(r.r2, 3), "R² ajustado": round(r.r2_ajustado, 3),
                       "Erro padrão (°C)": round(r.erro_padrao_resid, 3)})
    st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch")
    col_g, col_t = st.columns([1.6, 1])
    col_g.pyplot(gr.comparacao_modelos(res), width="stretch")
    col_t.markdown("A mesma série, três matrizes X diferentes. Sem as colunas de chuva (P) e de troca de "
                   "estação (D), a queda de cerca de 1 °C causada pelo novo equipamento em 2008 "
                   "\"esconde\" o aquecimento. Com elas, a tendência fica positiva e o R² sobe de 0,01 para 0,75.")
    escolha = st.radio("Coeficientes do modelo", list(res), index=len(res) - 1, horizontal=True)
    st.dataframe(res[escolha].tabela().round(4), hide_index=True, width="stretch")
    st.caption("p-valor < 0,05: o coeficiente é estatisticamente diferente de zero ao nível de 5%.")

# ---------------------------------------------------------------------------
with aba_matrizes:
    escolha_m = st.radio("Modelo", list(res), index=len(res) - 1, horizontal=True, key="mat")
    r = res[escolha_m]
    nomes = ["1" if c == "1" else {"t": "t", "chuva_100mm": "P", "automatica": "D"}[c] for c in r.colunas]
    st.markdown(f"**Modelo:** {modelo.MODELOS[escolha_m]['descricao']}  ·  "
                f"X tem {r.n} linhas (anos) e {r.k} colunas.")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown("**Matriz X e vetor y** (primeiras linhas)")
        dfX = matriz_df(r.X, nomes, 3)
        dfX.insert(0, "ano", serie["ano"].values)
        dfX["y (°C)"] = np.round(r.y, 3)
        st.dataframe(dfX, hide_index=True, height=260, width="stretch")
    with c2:
        st.markdown("**Equações normais** XᵀX · b = Xᵀy")
        st.dataframe(matriz_df(r.XtX, nomes, 3), hide_index=True, width="stretch")
        st.dataframe(matriz_df(r.Xty.reshape(-1, 1), ["Xᵀy"], 3), hide_index=True, width="stretch")
    st.markdown("**Eliminação de Gauss** na matriz aumentada [XᵀX | Xᵀy]")
    cab = [f"b{j}" for j in range(r.k)] + ["Xᵀy"]
    with st.expander(f"Ver as {len(r.passos) - 1} operações elementares, uma a uma"):
        for p in r.passos:
            st.markdown(f'<div class="passo">{p.descricao}</div>', unsafe_allow_html=True)
            st.dataframe(matriz_df(p.matriz, cab, 4), hide_index=True, width="stretch")
    st.markdown('<div class="passo">Matriz escalonada (triangular superior)</div>', unsafe_allow_html=True)
    st.dataframe(matriz_df(r.passos[-1].matriz, cab, 4), hide_index=True, width="stretch")
    st.markdown("**Substituição regressiva**")
    st.code("\n".join(r.retro), language=None)
    conf = modelo.conferir_com_numpy(r)
    c1, c2 = st.columns(2)
    c1.markdown(cartao("Resíduo ortogonal a X", f"‖Xᵀe‖ = {al.norma(r.ortogonalidade):.1e}",
                       "projeção de y no espaço-coluna de X"), unsafe_allow_html=True)
    c2.markdown(cartao("Conferência com NumPy", f"{max(conf.values()):.1e}",
                       "maior diferença para lstsq e QR"), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
with aba_passo:
    st.markdown("Exemplo pequeno, do jeito que se faz no papel: reta **T = b0 + b1·t** com 5 anos. "
                "Edite os valores para ver as contas mudarem.")
    ex = dados.exemplo_manual()
    ex_ed = st.data_editor(ex[["ano", "t", "temp_media"]].rename(columns={"temp_media": "y (°C)"}),
                           hide_index=True, disabled=["ano", "t"], width="stretch")
    y = ex_ed["y (°C)"].to_numpy(float)
    X = np.column_stack([np.ones(len(y)), ex_ed["t"].to_numpy(float)])
    XtX = al.produto(al.transposta(X), X)
    Xty = al.produto(al.transposta(X), y)
    sol = al.eliminacao_gauss(XtX, Xty, pivoteamento=False, nomes=["b0", "b1"])
    c1, c2 = st.columns(2)
    c1.markdown("**XᵀX**")
    c1.dataframe(matriz_df(XtX, ["1", "t"], 2), hide_index=True, width="stretch")
    c2.markdown("**Xᵀy**")
    c2.dataframe(matriz_df(Xty.reshape(-1, 1), ["Xᵀy"], 2), hide_index=True, width="stretch")
    st.markdown("**Contas de Xᵀy**")
    st.code(f"Σy   = {' + '.join(f'{v:.2f}' for v in y)}\n     = {Xty[0]:.2f}\n"
            f"Σt·y = {' + '.join(f'{int(t)}·{v:.2f}' for t, v in zip(ex_ed['t'], y))}\n     = {Xty[1]:.2f}",
            language=None)
    for p in sol.passos:
        st.markdown(f'<div class="passo">{p.descricao}</div>', unsafe_allow_html=True)
        st.dataframe(matriz_df(p.matriz, ["b0", "b1", "Xᵀy"], 4), hide_index=True, width="stretch")
    st.code("\n".join(sol.retro) + f"\n\nT = {sol.x[0]:.3f} + {sol.x[1]:.3f}·t", language=None)

# ---------------------------------------------------------------------------
with aba_sim:
    if "M3" not in res:
        st.info("O simulador usa o modelo M3; amplie o período para incluir as duas estações.")
    else:
        m3 = res["M3"]
        c1, c2, c3 = st.columns(3)
        ano = c1.number_input("Ano", 1970, 2060, 2030, 1)
        chuva = c2.slider("Chuva no ano (mm)", 100, 1800, int(round(serie["chuva_mm"].mean(), -1)), 10)
        base = c3.radio("Referência de medição", ["Estação automática (atual)", "Estação convencional"])
        d = 1 if base.startswith("Estação automática") else 0
        prev = modelo.prever(m3, [1, ano - dados.ANO_BASE, chuva / 100, d])
        k1, k2 = st.columns([1, 2])
        k1.markdown(cartao("Temperatura média prevista", f"{br(prev['previsto'])} °C",
                           f"intervalo de 95%: {br(prev['inf'])} a {br(prev['sup'])} °C"), unsafe_allow_html=True)
        k2.markdown(
            f'<div class="destaque">Conta feita: T = {br(m3.beta[0], 3)} {br(m3.beta[1], 4, True)}·({ano}−1970) '
            f'{br(m3.beta[2], 4, True)}·{br(chuva / 100, 1)} {br(m3.beta[3], 3, True)}·{d}. '
            "Projeções longe do período dos dados (1970–2018) supõem que a tendência continua linear, "
            "o que não é garantido.</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
with aba_dados:
    sob = dados.sobreposicao_estacoes(diarios)
    st.markdown(f"Série anual usada nos modelos. A chuva anual é estimada como média diária × 365. "
                f"Nos {sob['dias']} dias em que as duas estações mediram juntas, a automática marcou "
                f"em média {br(sob['diferenca_media'])} °C em relação à convencional.")
    mostrar = serie.rename(columns={"temp_media": "temp. média (°C)", "chuva_mm": "chuva (mm)",
                                    "chuva_100mm": "P (100 mm)", "automatica": "D"})
    st.dataframe(mostrar.round(3), hide_index=True, width="stretch")
    st.download_button("Baixar série anual (CSV)", serie.to_csv(index=False).encode("utf-8"),
                       "mossoro_serie_anual.csv", "text/csv")
