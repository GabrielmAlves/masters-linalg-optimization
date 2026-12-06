"""Questão 2 — Regressão linear, postos e mínimos quadrados (OLS).

Roda sozinho:  uv run python src/questao2.py
"""

import matplotlib.pyplot as plt
import numpy as np

from comum import checar, rng, salvar_figura, titulo
from dados import X_data, x_novo, y_prices
from questao1 import knn_regredir, matriz_distancias

# ---------------------------------------------------------------------------
# Valores exatos obtidos à mão no relatório (frações)
# ---------------------------------------------------------------------------
GRAM_EXATO = np.array([
    [6.0, 69 / 2, 177.0],
    [69 / 2, 941 / 4, 2065 / 2],
    [177.0, 2065 / 2, 5755.0],
])
XTY_EXATO = np.array([181 / 10, 2439 / 20, 533.0])
W_EXATO = np.array([151043 / 233463, 382013 / 778210, -81 / 5276])
E_EXATO = np.array([-65755 / 466926, 350453 / 1167315, -117127 / 466926,
                    -202381 / 1167315, 729461 / 4669260, 507071 / 4669260])
RSS_EXATO = 11166407 / 46692600
Y_LIN_EXATO = 3834907 / 1167315
Y_KNN_EXATO = 89 / 30  # Questão 1, item B.1


# ---------------------------------------------------------------------------
# Ferramentas
# ---------------------------------------------------------------------------
def matriz_projeto(X: np.ndarray) -> np.ndarray:
    """Acrescenta a coluna de uns (viés x0 = 1) à esquerda: [1 | X]."""
    return np.column_stack([np.ones(X.shape[0]), X])


def posto_eliminacao(A: np.ndarray, tol: float = 1e-10) -> int:
    """Posto por eliminação gaussiana com pivoteamento parcial.

    Conta quantos pivôs com |pivô| > tol·max|A| aparecem ao escalonar A.
    """
    A = np.array(A, dtype=np.float64)
    m, n = A.shape
    limiar = tol * max(np.max(np.abs(A)), 1.0)
    linha = 0
    for col in range(n):
        if linha == m:
            break
        p = linha + int(np.argmax(np.abs(A[linha:, col])))  # pivô de maior módulo
        if abs(A[p, col]) <= limiar:
            continue  # coluna sem pivô: dependente das anteriores
        A[[linha, p]] = A[[p, linha]]
        A[linha + 1:] -= np.outer(A[linha + 1:, col] / A[linha, col], A[linha])
        linha += 1
    return linha


# ---------------------------------------------------------------------------
# Figura: ajuste global (OLS) vs local (k-NN) em cortes passando por x_novo
# ---------------------------------------------------------------------------
def figura_global_local(w_hat: np.ndarray):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cortes = (
        (1, np.linspace(10, 45, 500), "idade $x_2$ (anos)", "área fixa $x_1 = 6{,}0$"),
        (0, np.linspace(1, 10, 500), "área $x_1$ (dezenas de m²)", "idade fixa $x_2 = 20$"),
    )
    for ax, (j, grade, rotulo, tit) in zip(axes, cortes):
        Q = np.tile(x_novo, (grade.size, 1))
        Q[:, j] = grade
        y_lin = matriz_projeto(Q) @ w_hat
        D = matriz_distancias(X_data, Q, "L2")  # (N, M)
        y_knn = np.array([knn_regredir(D[:, m], y_prices, 3) for m in range(grade.size)])
        ax.plot(grade, y_lin, lw=2, label="OLS (global, paramétrico)")
        ax.plot(grade, y_knn, lw=2, drawstyle="steps-mid",
                label="3-NN (local, não paramétrico)")
        ax.scatter([x_novo[j]], [Y_LIN_EXATO], c="tab:blue", s=60, zorder=3, edgecolor="k")
        ax.scatter([x_novo[j]], [Y_KNN_EXATO], c="tab:orange", s=60, zorder=3, edgecolor="k")
        ax.axvline(x_novo[j], color="red", ls=":", lw=1, label=r"$\mathbf{x}_{novo}$")
        ax.set_xlabel(rotulo)
        ax.set_ylabel(r"preço previsto $\hat y$")
        ax.set_title(f"Corte com {tit}")
        ax.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9)
    return fig


# ---------------------------------------------------------------------------
def main() -> None:
    titulo("Questão 2 — Regressão linear, postos e OLS")
    np.set_printoptions(precision=6, suppress=True)
    X = matriz_projeto(X_data)  # (6, 3)
    y = y_prices
    N, p = X.shape

    # ---- A.1 / A.2: sistema Xw = y e postos ---------------------------------
    print(f"\nA.1  X ∈ R^{N}x{p} (colunas: 1, x1, x2):\n{X}")
    Xy = np.column_stack([X, y])
    rk_X_el, rk_Xy_el = posto_eliminacao(X), posto_eliminacao(Xy)
    rk_X_np, rk_Xy_np = np.linalg.matrix_rank(X), np.linalg.matrix_rank(Xy)
    print(f"\nA.2  {N} equações, {p} incógnitas (sobredeterminado)")
    print(f"  rk(X)     = {rk_X_el} (eliminação) | {rk_X_np} (SVD, matrix_rank)")
    print(f"  rk([X|y]) = {rk_Xy_el} (eliminação) | {rk_Xy_np} (SVD, matrix_rank)")
    assert rk_X_el == rk_X_np == 3 and rk_Xy_el == rk_Xy_np == 4
    print("  rk(X) < rk([X|y])  =>  Xw = y é incompatível (Rouché–Capelli)")
    s = np.linalg.svd(Xy, compute_uv=False)
    print(f"  valores singulares de [X|y]: {s}  (o menor é > 0: posto 4)")

    # ---- A.3: coluna colinear x3 = 2,5 x1 ------------------------------------
    print("\nA.3  Acrescentando x3 = 2,5·x1")
    X4 = np.column_stack([X, 2.5 * X_data[:, 0]])
    G4 = X4.T @ X4
    print(f"  rk(X4) = {posto_eliminacao(X4)} (eliminação) | {np.linalg.matrix_rank(X4)} (SVD)")
    print(f"  rk(X4ᵀX4) = {np.linalg.matrix_rank(G4)}  (matriz 4x4)")
    assert posto_eliminacao(X4) == np.linalg.matrix_rank(X4) == np.linalg.matrix_rank(G4) == 3
    autoval = np.linalg.eigvalsh(G4)
    print(f"  autovalores de X4ᵀX4: {autoval}")
    print(f"  κ(X4ᵀX4) = {np.linalg.cond(G4):.3e}  (singular em aritmética exata)")
    n = np.array([0.0, 2.5, 0.0, -1.0])  # direção do núcleo: 2,5 x1 - x3 = 0
    checar("||X4 n||_inf (n = (0, 2.5, 0, -1))", np.max(np.abs(X4 @ n)), 1e-15)
    checar("menor autovalor de X4ᵀX4 / maior", abs(autoval[0]) / autoval[-1], 1e-14)

    w_mn = np.linalg.lstsq(X4, y, rcond=None)[0]  # solução de norma mínima
    print(f"  lstsq (norma mínima): w = {w_mn}")
    yhat3 = X @ W_EXATO
    for t in (0.0, 1.0, -3.7, 100.0):
        w_t = w_mn + t * n
        print(f"    t = {t:6.1f}: w = {w_t},  ||X4ᵀ(y - X4 w)||_inf = "
              f"{np.max(np.abs(X4.T @ (y - X4 @ w_t))):.1e}")
        checar(f"  ŷ(t={t}) = ŷ do modelo de 3 colunas", np.max(np.abs(X4 @ w_t - yhat3)), 1e-10)
    checar("w_mn ⊥ núcleo (n·w_mn)", abs(n @ w_mn), 1e-12)
    # ŵ de 3 colunas, completado com w3 = 0, também é ótimo no modelo de 4 colunas
    w_emb = np.append(W_EXATO, 0.0)
    checar("||X4ᵀ(y - X4·[ŵ, 0])||_inf", np.max(np.abs(X4.T @ (y - X4 @ w_emb))), 1e-10)

    # ---- B.1: equações normais ------------------------------------------------
    print("\nB.1  Equações normais XᵀX ŵ = Xᵀy")
    G = X.T @ X
    b = X.T @ y
    print(f"  XᵀX =\n{G}\n  Xᵀy = {b}")
    checar("||XᵀX - exato||_max", np.max(np.abs(G - GRAM_EXATO)), 1e-12)
    checar("||Xᵀy - exato||_max", np.max(np.abs(b - XTY_EXATO)), 1e-12)
    det = np.linalg.det(G)
    print(f"  det(XᵀX) = {det:.6f}  (exato: 233463/2 = {233463 / 2})")
    checar("|det(XᵀX) - 233463/2| / det", abs(det - 233463 / 2) / (233463 / 2), 1e-12)
    print(f"  κ(XᵀX) = {np.linalg.cond(G):.3e},  κ(X) = {np.linalg.cond(X):.3e}")

    w_solve = np.linalg.solve(G, b)
    w_lstsq, rss_lstsq, _, _ = np.linalg.lstsq(X, y, rcond=None)
    print(f"  ŵ (solve) = {w_solve}")
    print(f"  ŵ (lstsq) = {w_lstsq}")
    print(f"  ŵ (exato) = [151043/233463, 382013/778210, -81/5276] = {W_EXATO}")
    checar("||ŵ_solve - ŵ_exato||_inf", np.max(np.abs(w_solve - W_EXATO)), 1e-12)
    checar("||ŵ_lstsq - ŵ_exato||_inf", np.max(np.abs(w_lstsq - W_EXATO)), 1e-12)
    checar("||ŵ_solve - ŵ_lstsq||_inf", np.max(np.abs(w_solve - w_lstsq)), 1e-12)

    # ---- B.2: ortogonalidade do resíduo ---------------------------------------
    print("\nB.2  Resíduo ê = y - Xŵ")
    for nome, w in (("solve", w_solve), ("lstsq", w_lstsq)):
        checar(f"||Xᵀê||_inf ({nome})", np.max(np.abs(X.T @ (y - X @ w))), 1e-10)
    e = y - X @ w_solve
    yhat = X @ w_solve
    print(f"  ŷ = {yhat}\n  ê = {e}")
    checar("||ê - ê_exato||_inf", np.max(np.abs(e - E_EXATO)), 1e-12)
    checar("|Σ ê_i| (1ª linha de Xᵀê = 0)", abs(e.sum()), 1e-12)
    checar("|ŷᵀê| (ŷ ⊥ ê)", abs(yhat @ e), 1e-12)
    rss = e @ e
    print(f"  RSS = ||ê||² = {rss:.10f} (exato 11166407/46692600)")
    checar("|RSS - exato|", abs(rss - RSS_EXATO), 1e-12)
    checar("|RSS(lstsq) - exato|", abs(rss_lstsq[0] - RSS_EXATO), 1e-12)
    tss = np.sum((y - y.mean()) ** 2)
    print(f"  R² = 1 - RSS/TSS = {1 - rss / tss:.6f}")
    # Pitágoras: para qualquer w, ||y - Xw||² = ||ê||² + ||X(ŵ - w)||²
    W = rng().normal(scale=2.0, size=(1000, p))
    perda = np.sum((y[None, :] - W @ X.T) ** 2, axis=1)
    pit = rss + np.sum(((W_EXATO - W) @ X.T) ** 2, axis=1)
    checar("Pitágoras em 1000 w aleatórios (erro relativo)",
           np.max(np.abs(perda - pit) / perda), 1e-12)
    assert np.all(perda >= rss), "algum w aleatório teve perda menor que a do OLS"
    print(f"  menor perda entre 1000 w aleatórios: {perda.min():.4f} >= RSS = {rss:.4f}")

    # ---- B.3: predição e comparação com o k-NN ---------------------------------
    print("\nB.3  Predição em x_novo = (6, 20)")
    y_lin = np.array([1.0, *x_novo]) @ w_solve
    d2 = matriz_distancias(X_data, x_novo[None, :], "L2")[:, 0]
    y_knn = knn_regredir(d2, y_prices, 3)
    print(f"  ŷ_lin = {y_lin:.6f}  (exato 3834907/1167315)")
    print(f"  ŷ_kNN(k=3) = {y_knn:.6f}  (Q1: 89/30)")
    print(f"  diferença = {y_lin - y_knn:.6f}")
    checar("|ŷ_lin - exato|", abs(y_lin - Y_LIN_EXATO), 1e-12)
    checar("|ŷ_kNN - 89/30|", abs(y_knn - Y_KNN_EXATO), 1e-15)
    print(f"  ŷ_lin nos 3 vizinhos (4, 5, 1): {yhat[[3, 4, 0]]}")

    # ---- Figura -------------------------------------------------------------------
    fig = figura_global_local(w_solve)
    print(f"\n  figura salva: {salvar_figura(fig, 'q2_global_local').name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
