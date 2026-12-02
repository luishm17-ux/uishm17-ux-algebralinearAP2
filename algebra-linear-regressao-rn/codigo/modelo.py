"""
Regressão linear por mínimos quadrados, formulada com matrizes.

Dado o sistema sobredeterminado X b ≈ y (mais equações que incógnitas),
a solução de mínimos quadrados é a que minimiza ||y - X b||². Ela satisfaz
as equações normais

        X^T X b = X^T y

e geometricamente corresponde a projetar y no espaço-coluna de X:
o resíduo e = y - X b fica ortogonal a todas as colunas (X^T e = 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

import algebra as al

# Cada modelo é uma escolha de colunas para a matriz X.
MODELOS = {
    "M1": {
        "titulo": "Tendência simples",
        "colunas": ["1", "t"],
        "descricao": "T = b0 + b1·t",
    },
    "M2": {
        "titulo": "Tendência + chuva",
        "colunas": ["1", "t", "chuva_100mm"],
        "descricao": "T = b0 + b1·t + b2·P",
    },
    "M3": {
        "titulo": "Tendência + chuva + troca de estação",
        "colunas": ["1", "t", "chuva_100mm", "automatica"],
        "descricao": "T = b0 + b1·t + b2·P + b3·D",
    },
}

NOMES_COEF = {
    "1": "b0 (intercepto, °C)",
    "t": "b1 (tendência, °C/ano)",
    "chuva_100mm": "b2 (efeito da chuva, °C por 100 mm)",
    "automatica": "b3 (troca de estação, °C)",
}


@dataclass
class Resultado:
    codigo: str
    colunas: list[str]
    X: np.ndarray
    y: np.ndarray
    XtX: np.ndarray
    Xty: np.ndarray
    beta: np.ndarray
    ajustado: np.ndarray
    residuos: np.ndarray
    r2: float
    r2_ajustado: float
    erro_padrao_resid: float
    erro_padrao: np.ndarray
    estat_t: np.ndarray
    valor_p: np.ndarray
    ic95: np.ndarray
    XtX_inv: np.ndarray
    ortogonalidade: np.ndarray  # X^T e (deve ser ~0)
    passos: list
    retro: list

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def k(self) -> int:
        return self.X.shape[1]

    def tabela(self) -> pd.DataFrame:
        return pd.DataFrame({
            "coeficiente": [NOMES_COEF[c] for c in self.colunas],
            "estimativa": self.beta,
            "erro_padrao": self.erro_padrao,
            "t": self.estat_t,
            "p_valor": self.valor_p,
            "ic95_inf": self.ic95[:, 0],
            "ic95_sup": self.ic95[:, 1],
        })


def matriz_X(serie: pd.DataFrame, colunas: list[str]) -> np.ndarray:
    """Monta a matriz de projeto X: uma coluna de 1s e as variáveis escolhidas."""
    cols = [np.ones(len(serie)) if c == "1" else serie[c].to_numpy(float) for c in colunas]
    return np.column_stack(cols)


def minimos_quadrados(X: np.ndarray, y: np.ndarray, colunas: list[str] | None = None,
                      codigo: str = "") -> Resultado:
    """Ajusta o modelo resolvendo as equações normais com as funções de algebra.py."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    colunas = colunas or [f"x{j}" for j in range(k)]

    Xt = al.transposta(X)
    XtX = al.produto(Xt, X)          # matriz k x k
    Xty = al.produto(Xt, y)          # vetor k
    nomes = [f"b{j}" for j in range(k)]
    sol = al.eliminacao_gauss(XtX, Xty, pivoteamento=False, nomes=nomes)
    beta = sol.x

    ajustado = al.produto(X, beta)
    e = y - ajustado
    sqr = float(e @ e)                       # soma dos quadrados dos resíduos
    sqt = float((y - y.mean()) @ (y - y.mean()))
    r2 = 1 - sqr / sqt
    r2_aj = 1 - (sqr / (n - k)) / (sqt / (n - 1))
    s2 = sqr / (n - k)                       # variância dos resíduos
    XtX_inv = al.inversa(XtX)
    ep = np.sqrt(np.diag(s2 * XtX_inv))      # erro padrão de cada coeficiente
    tt = beta / ep
    p = 2 * stats.t.sf(np.abs(tt), df=n - k)
    tc = stats.t.ppf(0.975, df=n - k)
    ic = np.column_stack([beta - tc * ep, beta + tc * ep])

    return Resultado(codigo=codigo, colunas=colunas, X=X, y=y, XtX=XtX, Xty=Xty,
                     beta=beta, ajustado=ajustado, residuos=e, r2=r2, r2_ajustado=r2_aj,
                     erro_padrao_resid=float(np.sqrt(s2)), erro_padrao=ep, estat_t=tt,
                     valor_p=p, ic95=ic, XtX_inv=XtX_inv,
                     ortogonalidade=al.produto(Xt, e), passos=sol.passos, retro=sol.retro)


def ajustar(serie: pd.DataFrame, codigo: str) -> Resultado:
    colunas = MODELOS[codigo]["colunas"]
    X = matriz_X(serie, colunas)
    y = serie["temp_media"].to_numpy(float)
    return minimos_quadrados(X, y, colunas, codigo)


def ajustar_todos(serie: pd.DataFrame) -> dict[str, Resultado]:
    return {c: ajustar(serie, c) for c in MODELOS}


def conferir_com_numpy(res: Resultado) -> dict:
    """Conferência independente: compara com lstsq (SVD) e com a fatoração QR do NumPy."""
    b_lstsq = np.linalg.lstsq(res.X, res.y, rcond=None)[0]
    Q, R = np.linalg.qr(res.X)
    b_qr = np.linalg.solve(R, Q.T @ res.y)
    return {
        "dif_max_lstsq": float(np.max(np.abs(res.beta - b_lstsq))),
        "dif_max_qr": float(np.max(np.abs(res.beta - b_qr))),
    }


def numero_condicao(serie: pd.DataFrame) -> dict:
    """Mostra por que centralizar o tempo (t = ano - 1970) ajuda: compara cond(X^T X)."""
    anos = serie["ano"].to_numpy(float)
    X_ano = np.column_stack([np.ones_like(anos), anos])
    X_t = np.column_stack([np.ones_like(anos), serie["t"].to_numpy(float)])
    return {
        "cond_com_ano_bruto": float(np.linalg.cond(X_ano.T @ X_ano)),
        "cond_com_t_centralizado": float(np.linalg.cond(X_t.T @ X_t)),
    }


def prever(res: Resultado, x_novo: np.ndarray) -> dict:
    """Previsão pontual e intervalo de 95% para uma nova observação."""
    x_novo = np.asarray(x_novo, float)
    y_hat = float(x_novo @ res.beta)
    s = res.erro_padrao_resid
    h = float(x_novo @ res.XtX_inv @ x_novo)
    tc = stats.t.ppf(0.975, df=res.n - res.k)
    meia = tc * s * np.sqrt(1 + h)
    return {"previsto": y_hat, "inf": y_hat - meia, "sup": y_hat + meia}
