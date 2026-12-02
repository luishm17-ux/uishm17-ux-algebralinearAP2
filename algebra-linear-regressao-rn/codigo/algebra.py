"""
Operações de álgebra linear implementadas à mão.

Este módulo é o "motor" do projeto: as contas de mínimos quadrados
(transposta, produto de matrizes, eliminação de Gauss e inversa por
Gauss-Jordan) são feitas aqui, com laços explícitos, sem usar
numpy.linalg. O NumPy é usado apenas como contêiner de números
(arrays) e, no fim, como conferência independente dos resultados.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Operações básicas
# ---------------------------------------------------------------------------

def transposta(A: np.ndarray) -> np.ndarray:
    """Retorna A^T trocando linhas por colunas: (A^T)[j, i] = A[i, j]."""
    A = np.atleast_2d(np.asarray(A, dtype=float))
    m, n = A.shape
    T = np.zeros((n, m))
    for i in range(m):
        for j in range(n):
            T[j, i] = A[i, j]
    return T


def produto(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Produto de matrizes pela definição: C[i, j] = soma_k A[i, k] * B[k, j]."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    vetor = B.ndim == 1
    if vetor:
        B = B.reshape(-1, 1)
    m, n = A.shape
    n2, p = B.shape
    if n != n2:
        raise ValueError(f"Dimensões incompatíveis: {A.shape} x {B.shape}")
    C = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            soma = 0.0
            for k in range(n):
                soma += A[i, k] * B[k, j]
            C[i, j] = soma
    return C.ravel() if vetor else C


# ---------------------------------------------------------------------------
# Eliminação de Gauss com registro dos passos
# ---------------------------------------------------------------------------

@dataclass
class Passo:
    """Um passo da eliminação: a operação feita e a matriz aumentada depois dela."""
    descricao: str
    matriz: np.ndarray


@dataclass
class SolucaoGauss:
    x: np.ndarray
    passos: list[Passo] = field(default_factory=list)
    retro: list[str] = field(default_factory=list)


def eliminacao_gauss(A: np.ndarray, b: np.ndarray, pivoteamento: bool = True,
                     nomes: list[str] | None = None, casas: int = 4) -> SolucaoGauss:
    """
    Resolve A x = b por eliminação de Gauss + substituição regressiva.

    - pivoteamento=True usa pivoteamento parcial (troca pela linha de maior pivô),
      o que dá estabilidade numérica em sistemas gerais.
    - Para as equações normais X^T X b = X^T y o pivoteamento é dispensável,
      pois X^T X é simétrica definida positiva (todos os pivôs são positivos).

    Cada operação elementar é registrada em `passos`, o que permite mostrar
    a resolução passo a passo na interface e no artigo.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).ravel()
    n = A.shape[0]
    if A.shape != (n, n) or b.shape[0] != n:
        raise ValueError("A precisa ser quadrada e b compatível.")
    nomes = nomes or [f"x{i}" for i in range(n)]
    M = np.column_stack([A, b])  # matriz aumentada [A | b]
    passos = [Passo("Matriz aumentada inicial [A | b]", M.copy())]

    for k in range(n - 1):
        if pivoteamento:
            p = k + int(np.argmax(np.abs(M[k:, k])))
            if p != k:
                M[[k, p]] = M[[p, k]]
                passos.append(Passo(f"Troca L{k + 1} <-> L{p + 1} (pivoteamento parcial)", M.copy()))
        if abs(M[k, k]) < 1e-14:
            raise np.linalg.LinAlgError("Pivô nulo: o sistema não tem solução única.")
        for i in range(k + 1, n):
            fator = M[i, k] / M[k, k]
            if fator == 0:
                continue
            M[i, k:] = M[i, k:] - fator * M[k, k:]
            M[i, k] = 0.0  # zera exatamente (evita resíduo de arredondamento)
            passos.append(Passo(
                f"L{i + 1} <- L{i + 1} - ({fator:.{casas}f}) * L{k + 1}", M.copy()))

    if abs(M[n - 1, n - 1]) < 1e-14:
        raise np.linalg.LinAlgError("Pivô nulo: o sistema não tem solução única.")

    # Substituição regressiva
    x = np.zeros(n)
    retro = []
    for i in range(n - 1, -1, -1):
        soma = sum(M[i, j] * x[j] for j in range(i + 1, n))
        x[i] = (M[i, n] - soma) / M[i, i]
        if i == n - 1:
            retro.append(f"{nomes[i]} = {M[i, n]:.{casas}f} / {M[i, i]:.{casas}f} = {x[i]:.{casas}f}")
        else:
            retro.append(f"{nomes[i]} = ({M[i, n]:.{casas}f} - {soma:.{casas}f}) / {M[i, i]:.{casas}f} = {x[i]:.{casas}f}")
    return SolucaoGauss(x=x, passos=passos, retro=retro)


def inversa(A: np.ndarray) -> np.ndarray:
    """Inversa por Gauss-Jordan: escalona [A | I] até chegar em [I | A^-1]."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    M = np.column_stack([A, np.eye(n)])
    for k in range(n):
        p = k + int(np.argmax(np.abs(M[k:, k])))
        if abs(M[p, k]) < 1e-14:
            raise np.linalg.LinAlgError("Matriz singular: não possui inversa.")
        M[[k, p]] = M[[p, k]]
        M[k] = M[k] / M[k, k]
        for i in range(n):
            if i != k:
                M[i] = M[i] - M[i, k] * M[k]
    return M[:, n:]


def norma(v: np.ndarray) -> float:
    """Norma euclidiana ||v|| = raiz(v . v)."""
    return float(np.sqrt(sum(x * x for x in np.ravel(v))))
