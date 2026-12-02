"""
Testes das funções de álgebra linear feitas à mão, comparando com o NumPy.

Executar a partir da raiz do repositório:
    python -m pytest testes
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "codigo"))

import algebra as al  # noqa: E402
import modelo  # noqa: E402

rng = np.random.default_rng(42)


def test_transposta_e_produto():
    A = rng.normal(size=(4, 3))
    B = rng.normal(size=(3, 5))
    assert np.allclose(al.transposta(A), A.T)
    assert np.allclose(al.produto(A, B), A @ B)


def test_gauss_com_e_sem_pivoteamento():
    A = rng.normal(size=(4, 4)) + 4 * np.eye(4)
    b = rng.normal(size=4)
    for piv in (True, False):
        assert np.allclose(al.eliminacao_gauss(A, b, pivoteamento=piv).x, np.linalg.solve(A, b))


def test_inversa():
    A = rng.normal(size=(4, 4)) + 4 * np.eye(4)
    assert np.allclose(al.inversa(A) @ A, np.eye(4))


def test_minimos_quadrados_igual_lstsq_e_residuo_ortogonal():
    X = np.column_stack([np.ones(30), rng.normal(size=(30, 2))])
    y = X @ np.array([1.0, 2.0, -3.0]) + rng.normal(scale=0.1, size=30)
    r = modelo.minimos_quadrados(X, y)
    assert np.allclose(r.beta, np.linalg.lstsq(X, y, rcond=None)[0])
    assert np.allclose(r.ortogonalidade, 0, atol=1e-9)  # X^T e = 0


def test_exemplo_do_artigo():
    # Exemplo resolvido à mão no artigo (2003-2007)
    XtX = np.array([[5.0, 10.0], [10.0, 30.0]])
    Xty = np.array([139.72, 279.83])
    b = al.eliminacao_gauss(XtX, Xty, pivoteamento=False).x
    assert np.allclose(b, [27.866, 0.039])
