"""
Mossoró está esquentando? — regressão linear por mínimos quadrados.

Executa o projeto do início ao fim:
  1. lê os dados diários do INMET (Mossoró/RN) e monta a série anual;
  2. resolve as equações normais X^T X b = X^T y para três modelos;
  3. confere os resultados com o NumPy (lstsq e QR);
  4. resolve à mão (com registro dos passos) um exemplo pequeno de 5 anos;
  5. salva tabelas, figuras e um resumo em resultados/.

Uso (a partir da pasta raiz do repositório):
    python codigo/main.py
    python codigo/main.py --min-dias 330      # critério de completude mais rígido
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

import algebra as al
import dados
import graficos
import modelo

RES = dados.RAIZ / "resultados"


def fmt_matriz(M: np.ndarray, casas: int = 4) -> str:
    M = np.atleast_2d(M)
    txt = [[f"{v:.{casas}f}" for v in linha] for linha in M]
    larg = max(len(s) for linha in txt for s in linha)
    return "\n".join("  [ " + "  ".join(s.rjust(larg) for s in linha) + " ]" for linha in txt)


def titulo(txt: str) -> None:
    print(f"\n{txt}\n" + "─" * len(txt))


def exemplo_passo_a_passo() -> tuple[str, dict]:
    """Regressão de 5 anos (2003-2007) resolvida com registro de cada operação."""
    ex = dados.exemplo_manual()
    X = np.column_stack([np.ones(len(ex)), ex["t"].to_numpy(float)])
    y = ex["temp_media"].to_numpy(float)
    Xt = al.transposta(X)
    XtX = al.produto(Xt, X)
    Xty = al.produto(Xt, y)
    sol = al.eliminacao_gauss(XtX, Xty, pivoteamento=False, nomes=["b0", "b1"])
    linhas = ["EXEMPLO RESOLVIDO PASSO A PASSO (anos 2003 a 2007, t = ano - 2003)", ""]
    linhas += ["Dados (temperatura média anual, °C, arredondada a 2 casas):"]
    linhas += [f"  {a}  t={int(t)}  y={v:.2f}" for a, t, v in zip(ex.ano, ex.t, ex.temp_media)]
    linhas += ["", "Matriz X (coluna de 1s e coluna t):", fmt_matriz(X, 0),
               "", "Vetor y:", fmt_matriz(y.reshape(-1, 1), 2),
               "", "X^T X:", fmt_matriz(XtX, 2), "", "X^T y:", fmt_matriz(Xty.reshape(-1, 1), 2),
               "", "Eliminação de Gauss na matriz aumentada [X^T X | X^T y]:"]
    for p in sol.passos:
        linhas += [f"  {p.descricao}", fmt_matriz(p.matriz, 4)]
    linhas += ["", "Substituição regressiva:"] + [f"  {r}" for r in sol.retro]
    linhas += ["", f"Reta ajustada: T = {sol.x[0]:.4f} + {sol.x[1]:.4f}·t"]
    info = {"anos": ex["ano"].tolist(), "t": ex["t"].tolist(), "y": y.tolist(),
            "XtX": XtX.tolist(), "Xty": Xty.tolist(), "beta": sol.x.tolist()}
    return "\n".join(linhas), info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Regressão linear da temperatura de Mossoró/RN")
    ap.add_argument("--min-dias", type=int, default=300,
                    help="mínimo de dias com dados para o ano entrar na análise (padrão: 300)")
    args = ap.parse_args(argv)
    for pasta in (RES / "tabelas", RES / "figuras"):
        pasta.mkdir(parents=True, exist_ok=True)

    print("\nMOSSORÓ ESTÁ ESQUENTANDO?  ·  Mínimos quadrados com dados do INMET")
    print("═" * 66)

    # 1. Dados ----------------------------------------------------------------
    serie = dados.montar_serie_anual(min_dias=args.min_dias)
    sob = dados.sobreposicao_estacoes()
    (dados.PASTA_DADOS / "processados").mkdir(parents=True, exist_ok=True)
    serie.to_csv(dados.PASTA_DADOS / "processados" / "mossoro_serie_anual.csv", index=False)
    titulo("1. Dados")
    print(f"Anos válidos: {len(serie)} (de {serie.ano.min()} a {serie.ano.max()}), "
          f"critério: ≥ {args.min_dias} dias com dados")
    print(f"  convencional (82591): {(serie.estacao == 'convencional').sum()} anos  ·  "
          f"automática (A318): {(serie.estacao == 'automatica').sum()} anos")
    print(f"Sobreposição das estações: {sob['dias']} dias ({sob['inicio']} a {sob['fim']}); "
          f"a automática marca em média {sob['diferenca_media']:+.2f} °C em relação à convencional")

    # 2. Modelos --------------------------------------------------------------
    res = modelo.ajustar_todos(serie)
    titulo("2. Modelos (equações normais resolvidas por eliminação de Gauss própria)")
    metricas = []
    for cod, r in res.items():
        m = modelo.MODELOS[cod]
        conf = modelo.conferir_com_numpy(r)
        print(f"\n{cod} · {m['titulo']}   {m['descricao']}")
        for nome, b, ep, p in zip(r.colunas, r.beta, r.erro_padrao, r.valor_p):
            print(f"   {modelo.NOMES_COEF[nome]:<38} {b:+10.4f}  (erro padrão {ep:.4f}, p = {p:.4f})")
        print(f"   R² = {r.r2:.3f}   R² ajustado = {r.r2_ajustado:.3f}   "
              f"tendência = {r.beta[1] * 10:+.3f} °C/década")
        print(f"   ‖X^T e‖ = {al.norma(r.ortogonalidade):.2e} (resíduo ortogonal às colunas de X)")
        print(f"   conferência NumPy: dif. máx. lstsq = {conf['dif_max_lstsq']:.1e}, "
              f"QR = {conf['dif_max_qr']:.1e}")
        r.tabela().to_csv(RES / "tabelas" / f"coeficientes_{cod}.csv", index=False, float_format="%.6f")
        metricas.append({"modelo": cod, "descricao": m["descricao"], "n": r.n, "k": r.k,
                         "r2": r.r2, "r2_ajustado": r.r2_ajustado,
                         "erro_padrao_residuos": r.erro_padrao_resid,
                         "tendencia_C_por_decada": r.beta[1] * 10,
                         "ic95_tendencia_inf": r.ic95[1, 0] * 10,
                         "ic95_tendencia_sup": r.ic95[1, 1] * 10,
                         "norma_Xte": al.norma(r.ortogonalidade), **conf})
    pd.DataFrame(metricas).to_csv(RES / "tabelas" / "metricas_modelos.csv", index=False,
                                  float_format="%.6f")

    m3 = res["M3"]
    with open(RES / "equacoes_normais_M3.txt", "w", encoding="utf-8") as f:
        f.write("Modelo M3: T = b0 + b1·t + b2·P + b3·D\n\n")
        f.write("Primeiras 5 linhas de X [1, t, P (100 mm), D]:\n" + fmt_matriz(m3.X[:5], 4) + "\n\n")
        f.write("X^T X:\n" + fmt_matriz(m3.XtX, 4) + "\n\nX^T y:\n" + fmt_matriz(m3.Xty.reshape(-1, 1), 4))
        f.write("\n\nEliminação de Gauss:\n")
        for p in m3.passos:
            f.write(f"  {p.descricao}\n{fmt_matriz(p.matriz, 4)}\n")
        f.write("\nSubstituição regressiva:\n" + "\n".join("  " + r for r in m3.retro) + "\n")
        f.write("\nX^T e (deve ser ~0):\n" + fmt_matriz(m3.ortogonalidade.reshape(-1, 1), 10) + "\n")

    # Robustez: só a estação convencional (sem troca de equipamento) -------------
    conv = serie[serie.estacao == "convencional"].reset_index(drop=True)
    rob = modelo.ajustar(conv, "M2")
    titulo("Robustez: M2 usando só a estação convencional (1970–2007)")
    print(f"{len(conv)} anos  ·  tendência = {rob.beta[1] * 10:+.3f} °C/década "
          f"(IC 95%: {rob.ic95[1, 0] * 10:+.3f} a {rob.ic95[1, 1] * 10:+.3f})  ·  "
          f"chuva = {rob.beta[2]:+.4f} °C/100 mm  ·  R² = {rob.r2:.3f}")

    # 3. Condicionamento -------------------------------------------------------
    cond = modelo.numero_condicao(serie)
    titulo("3. Por que usar t = ano − 1970?")
    print(f"cond(X^T X) com o ano bruto:      {cond['cond_com_ano_bruto']:.2e}")
    print(f"cond(X^T X) com t centralizado:   {cond['cond_com_t_centralizado']:.2e}")

    # 4. Exemplo à mão --------------------------------------------------------
    txt, ex = exemplo_passo_a_passo()
    (RES / "passo_a_passo_exemplo.txt").write_text(txt + "\n", encoding="utf-8")
    titulo("4. Exemplo resolvido à mão (2003–2007)")
    print(txt)

    # 5. Previsão ilustrativa ---------------------------------------------------
    p_med = float(serie["chuva_100mm"].mean())
    prev = {}
    for ano in (2030, 2050):
        prev[ano] = modelo.prever(m3, [1, ano - 1970, p_med, 1])
    titulo("5. Projeção ilustrativa (M3, chuva média, estação automática)")
    for ano, p in prev.items():
        print(f"{ano}: {p['previsto']:.2f} °C  (intervalo de 95%: {p['inf']:.2f} a {p['sup']:.2f} °C)")

    # 6. Figuras ---------------------------------------------------------------
    fig_dir = RES / "figuras"
    graficos.salvar(graficos.serie_anual(serie, res["M1"], m3), fig_dir / "fig1_serie_anual.png")
    graficos.salvar(graficos.chuva_temperatura(serie, m3), fig_dir / "fig2_chuva_temperatura.png")
    graficos.salvar(graficos.comparacao_modelos(res), fig_dir / "fig3_comparacao_modelos.png")
    graficos.salvar(graficos.residuos(serie, m3), fig_dir / "fig4_residuos_M3.png")

    resumo = {
        "anos_validos": len(serie), "periodo": [int(serie.ano.min()), int(serie.ano.max())],
        "min_dias": args.min_dias, "sobreposicao": sob, "condicionamento": cond,
        "modelos": {c: {"beta": r.beta.tolist(), "erro_padrao": r.erro_padrao.tolist(),
                        "p_valor": r.valor_p.tolist(), "r2": r.r2, "r2_ajustado": r.r2_ajustado,
                        "XtX": r.XtX.tolist(), "Xty": r.Xty.tolist(),
                        "norma_Xte": al.norma(r.ortogonalidade)} for c, r in res.items()},
        "robustez_so_convencional_M2": {"anos": len(conv), "beta": rob.beta.tolist(),
                                        "ic95_tendencia": (rob.ic95[1] * 10).tolist(), "r2": rob.r2},
        "exemplo_manual": ex,
        "projecao_M3": {str(a): p for a, p in prev.items()},
        "chuva_media_100mm": p_med,
    }
    (RES / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    titulo("Pronto")
    print("Resultados salvos em resultados/ (figuras, tabelas, passo a passo e resumo.json)")
    print("Para a interface: streamlit run app.py\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
