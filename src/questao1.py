"""Questão 1 — Normas, métricas, escala e o algoritmo k-NN.

Roda sozinho:  uv run python src/questao1.py
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse

from comum import checar, salvar_figura, titulo
from dados import X_data, c_labels, x_novo, y_prices

NORMAS = ("L1", "L2", "Linf")


# ---------------------------------------------------------------------------
# Parte A — distâncias, ranking, escala e cosseno
# ---------------------------------------------------------------------------
def matriz_distancias(X: np.ndarray, Q: np.ndarray, norma: str) -> np.ndarray:
    """Distâncias entre cada linha de X (N×d) e cada linha de Q (M×d) → N×M.

    Totalmente vetorizada por broadcasting: Delta[i, j, :] = X[i] - Q[j].
    """
    delta = X[:, None, :] - Q[None, :, :]  # (N, M, d)
    if norma == "L1":
        return np.sum(np.abs(delta), axis=-1)
    if norma == "L2":
        return np.sqrt(np.sum(delta**2, axis=-1))
    if norma == "Linf":
        return np.max(np.abs(delta), axis=-1)
    raise ValueError(f"norma desconhecida: {norma}")


def ranking(dist: np.ndarray) -> np.ndarray:
    """Índices das amostras do mais próximo ao mais distante.

    'stable' faz empates manterem a ordem original (menor índice primeiro).
    """
    return np.argsort(dist, kind="stable")


def empates(dist: np.ndarray, tol: float = 1e-12) -> list[tuple[int, ...]]:
    """Grupos de amostras (numeradas de 1 a N) com a mesma distância."""
    grupos = []
    for v in np.unique(np.round(dist, 12)):
        idx = np.flatnonzero(np.abs(dist - v) < tol)
        if idx.size > 1:
            grupos.append(tuple(int(i) + 1 for i in idx))
    return grupos


def zscore(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Padronização z-score com desvio-padrão amostral (ddof=1)."""
    mu = X.mean(axis=0)
    sigma = X.std(axis=0, ddof=1)
    return (X - mu) / sigma, mu, sigma


def d_cos(u: np.ndarray, v: np.ndarray) -> float:
    """Dissimilaridade por cosseno: 1 - <u, v> / (||u|| ||v||)."""
    return float(1.0 - u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


# ---------------------------------------------------------------------------
# Parte B — k-NN
# ---------------------------------------------------------------------------
def knn_classificar(dist: np.ndarray, classes: np.ndarray, k: int) -> int:
    """Voto majoritário simples entre os k vizinhos mais próximos."""
    vizinhos = ranking(dist)[:k]
    votos = np.bincount(classes[vizinhos])
    return int(np.argmax(votos))


def knn_regredir(dist: np.ndarray, alvos: np.ndarray, k: int) -> float:
    """Média aritmética simples dos alvos dos k vizinhos mais próximos."""
    vizinhos = ranking(dist)[:k]
    return float(np.mean(alvos[vizinhos]))


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def _painel(ax, X, q, raio, viz, titulo_ax, rotulos):
    cores = np.where(c_labels == 1, "tab:orange", "tab:blue")
    ax.scatter(X[:, 0], X[:, 1], c=cores, s=60, zorder=3, edgecolor="k")
    for cls, cor in ((0, "tab:blue"), (1, "tab:orange")):
        ax.scatter([], [], c=cor, s=60, edgecolor="k", label=f"classe {cls}")
    for i, (a, b) in enumerate(X):
        ax.annotate(str(i + 1), (a, b), textcoords="offset points", xytext=(6, 4))
    ax.scatter(*q, marker="*", s=250, c="red", zorder=4, label=r"$\mathbf{x}_{novo}$")
    ax.scatter(X[viz, 0], X[viz, 1], s=220, facecolor="none", edgecolor="green",
               lw=2, zorder=2, label="3 vizinhos ($L_2$)")
    ax.add_patch(Circle(q, raio, fill=False, ls="--", color="gray"))
    ax.set_aspect("equal")
    ax.set_title(titulo_ax)
    ax.set_xlabel(rotulos[0])
    ax.set_ylabel(rotulos[1])
    ax.grid(alpha=0.3)


def figura_escala(d2_bruto, d2_pad, Xz, qz, mu, sigma):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    viz_b = ranking(d2_bruto)[:3]
    viz_p = ranking(d2_pad)[:3]

    # (a) espaço bruto: círculo L2 e, tracejada, a bola do espaço padronizado
    _painel(axes[0], X_data, x_novo, d2_bruto[viz_b[-1]], viz_b,
            "(a) Atributos brutos", ("área $x_1$", "idade $x_2$"))
    r = d2_pad[viz_p[-1]]
    axes[0].add_patch(Ellipse(x_novo, 2 * r * sigma[0], 2 * r * sigma[1],
                              fill=False, color="purple", lw=1.5,
                              label="bola padronizada vista no espaço bruto"))
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8)

    # (b) espaço padronizado
    _painel(axes[1], Xz, qz, r, viz_p, "(b) Atributos padronizados (z-score)",
            ("$z_1$", "$z_2$"))
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def figura_bolas():
    """Bolas unitárias das três normas em R^2."""
    t = np.linspace(0, 2 * np.pi, 400)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], label=r"$\|x\|_1 \leq 1$")
    ax.plot(np.cos(t), np.sin(t), label=r"$\|x\|_2 \leq 1$")
    ax.plot([1, -1, -1, 1, 1], [1, 1, -1, -1, 1], label=r"$\|x\|_\infty \leq 1$")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8)
    ax.set_title("Bolas unitárias em $\\mathbb{R}^2$")
    return fig


# ---------------------------------------------------------------------------
def main() -> None:
    titulo("Questão 1 — Normas, métricas e k-NN")
    N = len(X_data)
    q = x_novo[None, :]  # (1, 2)

    # ---- A.1: distâncias a x_novo nas três normas --------------------------
    D = {n: matriz_distancias(X_data, q, n)[:, 0] for n in NORMAS}
    delta = X_data - x_novo
    print("\nA.1  Delta = x_i - x_novo e distâncias:")
    print("   i   Δx1    Δx2  |    L1       L2      Linf")
    for i in range(N):
        print(f"  {i + 1}  {delta[i, 0]:5.1f}  {delta[i, 1]:5.1f}  | "
              f"{D['L1'][i]:6.3f}  {D['L2'][i]:7.4f}  {D['Linf'][i]:6.3f}")

    print("\n  Ranking (amostras do mais próximo ao mais distante):")
    for n in NORMAS:
        print(f"    {n:4s}: {ranking(D[n]) + 1}   empates: {empates(D[n]) or 'nenhum'}")

    # valores exatos calculados à mão no relatório
    exato = {
        "L1": np.array([11, 19, 23, 3.5, 7, 19]),
        "L2": np.sqrt([101, 325, 409, 7.25, 29, 241]),
        "Linf": np.array([10, 18, 20, 2.5, 5, 15]),
    }
    print("\n  Conferência com as contas à mão:")
    for n in NORMAS:
        checar(f"max |d_{n} numpy - exato|", np.max(np.abs(D[n] - exato[n])), 1e-12)

    # matriz completa 6×6 (vetorização entre todas as amostras)
    D_full = matriz_distancias(X_data, X_data, "L2")
    checar("matriz 6x6 L2 simétrica", np.max(np.abs(D_full - D_full.T)), 1e-15)
    checar("diagonal da matriz 6x6 nula", np.max(np.abs(np.diag(D_full))), 1e-15)

    # ---- A.2: efeito da escala ---------------------------------------------
    print("\nA.2  Efeito da escala")
    print(f"  fração de d2^2 devida a x2 (idade): "
          f"{np.round(delta[:, 1] ** 2 / D['L2'] ** 2, 3)}")
    Xz, mu, sigma = zscore(X_data)
    qz = (x_novo - mu) / sigma  # mesma transformação (mu, sigma do treino)
    print(f"  mu = {mu},  sigma (ddof=1) = {np.round(sigma, 4)}")
    print(f"  sigma2^2 / sigma1^2 = {sigma[1] ** 2 / sigma[0] ** 2:.3f}")
    print(f"  x_novo padronizado = {np.round(qz, 4)}")
    d2_pad = matriz_distancias(Xz, qz[None, :], "L2")[:, 0]
    print(f"  d2 padronizada: {np.round(d2_pad, 4)}")
    print(f"  ranking bruto:       {ranking(D['L2']) + 1}")
    print(f"  ranking padronizado: {ranking(d2_pad) + 1}")
    d2_pad_exato = np.sqrt(delta[:, 0] ** 2 / sigma[0] ** 2 + delta[:, 1] ** 2 / sigma[1] ** 2)
    checar("d2 padronizada = sqrt(Δ1²/s1² + Δ2²/s2²)", np.max(np.abs(d2_pad - d2_pad_exato)), 1e-12)

    # ---- A.3: cosseno viola a desigualdade triangular ----------------------
    print("\nA.3  Contraexemplo do cosseno")
    u = np.array([1.0, 0.0])
    v = np.array([1.0, 1.0]) / np.sqrt(2)
    w = np.array([0.0, 1.0])
    duw, duv, dvw = d_cos(u, w), d_cos(u, v), d_cos(v, w)
    print(f"  d(u,w) = {duw:.6f}   d(u,v) + d(v,w) = {duv + dvw:.6f}")
    checar("|d(u,w) - 1|", abs(duw - 1.0), 1e-15)
    checar("|d(u,v)+d(v,w) - (2 - sqrt2)|", abs(duv + dvw - (2 - np.sqrt(2))), 1e-15)
    assert duw > duv + dvw, "a desigualdade triangular deveria ser violada"
    print(f"  violação: d(u,w) - [d(u,v)+d(v,w)] = {duw - duv - dvw:.6f} = sqrt2 - 1")
    # família geral: vetores a 0, θ e 2θ violam para todo θ em (0, π/2)
    thetas = np.linspace(0.01, np.pi - 0.01, 2000)
    lado_esq = 1 - np.cos(2 * thetas)
    lado_dir = 2 * (1 - np.cos(thetas))
    viola = lado_esq > lado_dir
    print(f"  θ ∈ (0, π): violação ocorre para θ < {thetas[viola].max():.4f} "
          f"(π/2 = {np.pi / 2:.4f})")

    # ---- B.1: k-NN com L2 ---------------------------------------------------
    print("\nB.1  k-NN (L2, dados brutos)")
    for k in (1, 3, 6):
        viz = ranking(D["L2"])[:k]
        c_hat = knn_classificar(D["L2"], c_labels, k)
        y_hat = knn_regredir(D["L2"], y_prices, k)
        print(f"  k={k}: vizinhos {viz + 1}, classes {c_labels[viz]}, "
              f"ĉ = {c_hat}, ŷ = {y_hat:.4f}")
    assert knn_classificar(D["L2"], c_labels, 1) == 0
    assert knn_classificar(D["L2"], c_labels, 3) == 0
    checar("|ŷ(k=3) - 89/30|", abs(knn_regredir(D["L2"], y_prices, 3) - 89 / 30), 1e-15)

    print("\n  Para comparação, k-NN com dados padronizados:")
    for k in (1, 3):
        print(f"  k={k}: vizinhos {ranking(d2_pad)[:k] + 1}, "
              f"ĉ = {knn_classificar(d2_pad, c_labels, k)}, "
              f"ŷ = {knn_regredir(d2_pad, y_prices, k):.4f}")

    # ---- Figuras -------------------------------------------------------------
    fig = figura_escala(D["L2"], d2_pad, Xz, qz, mu, sigma)
    print(f"\n  figura salva: {salvar_figura(fig, 'q1_escala').name}")
    plt.close(fig)
    fig = figura_bolas()
    print(f"  figura salva: {salvar_figura(fig, 'q1_bolas').name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
