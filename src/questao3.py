"""Questão 3 — Projeção ortogonal, teorema espectral e SVD.

Roda sozinho:  uv run python src/questao3.py

Partes: A (projeção), B (espectral, definitude, condicionamento),
C (SVD reduzida) e D (posto 1, Eckart–Young–Mirsky, polar).
"""

import matplotlib.pyplot as plt
import numpy as np

from comum import checar, salvar_figura, titulo
from dados import A_mat, y_A

# ---------------------------------------------------------------------------
# Valores exatos obtidos à mão no relatório
# ---------------------------------------------------------------------------
N_COL = np.array([1.0, -1.0, -1.0])          # normal de Col(A): v1 - v2 - v3 = 0
S_EXATO = np.array([[2.0, 1.0], [1.0, 2.0]])
ATY_EXATO = np.array([5.0, 5.0])
W_EXATO = np.array([5 / 3, 5 / 3])
YHAT_EXATO = np.array([10 / 3, 5 / 3, 5 / 3])
E_EXATO = np.array([2 / 3, -2 / 3, -2 / 3])
PI_EXATO = np.array([[2, 1, 1], [1, 2, -1], [1, -1, 2]]) / 3   # projeção sobre Col(A)
LAMBDA_EXATO = np.array([3.0, 1.0])          # ordem decrescente
Q_EXATO = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)  # colunas q1, q2

# Parte C/D: SVD reduzida A = U Σ Vᵀ, posto 1 e polar
SIGMA_EXATO = np.array([np.sqrt(3), 1.0])
V_EXATO = Q_EXATO
U_EXATO = np.column_stack([np.array([2.0, 1.0, 1.0]) / np.sqrt(6),
                           np.array([0.0, -1.0, 1.0]) / np.sqrt(2)])
A1_EXATO = np.array([[1.0, 1.0], [0.5, 0.5], [0.5, 0.5]])        # σ1 u1 v1ᵀ
_a = np.sqrt(3) / 6
O_EXATO = np.array([[2 * _a, 2 * _a], [_a - 0.5, _a + 0.5], [_a + 0.5, _a - 0.5]])
P_EXATO = np.array([[np.sqrt(3) + 1, np.sqrt(3) - 1],
                    [np.sqrt(3) - 1, np.sqrt(3) + 1]]) / 2           # V Σ Vᵀ = S^{1/2}


# ---------------------------------------------------------------------------
# Figura: projeção de y_A sobre o plano Col(A) em R^3
# ---------------------------------------------------------------------------
def figura_projecao():
    fig = plt.figure(figsize=(6.5, 5.5))
    ax = fig.add_subplot(projection="3d")
    a, b = np.meshgrid(np.linspace(-0.5, 3.5, 10), np.linspace(-0.5, 2.5, 10))
    plano = a[..., None] * A_mat[:, 0] + b[..., None] * A_mat[:, 1]  # a·col1 + b·col2
    ax.plot_surface(plano[..., 0], plano[..., 1], plano[..., 2], alpha=0.18, color="tab:blue")
    o = np.zeros(3)
    setas = (
        (o, y_A, "k", r"$\mathbf{y}_{\mathcal{A}}$"),
        (o, YHAT_EXATO, "tab:blue", r"$\hat{\mathbf{y}} = \mathcal{A}\hat{\mathbf{w}}$"),
        (YHAT_EXATO, E_EXATO, "tab:red", r"$\hat{\mathbf{e}}$"),
        (o, A_mat[:, 0], "tab:green", r"$\mathbf{a}_1$"),
        (o, A_mat[:, 1], "tab:olive", r"$\mathbf{a}_2$"),
    )
    for ini, vet, cor, rot in setas:
        ax.quiver(*ini, *vet, color=cor, lw=2, arrow_length_ratio=0.08, label=rot)
    ax.set_xlabel("$v_1$")
    ax.set_ylabel("$v_2$")
    ax.set_zlabel("$v_3$")
    # vista quase de perfil ao plano (direção (0,-1,1) ⟂ n) e eixos na mesma escala,
    # para o ângulo reto entre ê e o plano aparecer sem distorção
    ax.view_init(elev=35, azim=-75)
    ax.set_box_aspect(np.ptp(plano.reshape(-1, 3), axis=0))
    ax.set_title(r"Projeção sobre $\mathrm{Col}(\mathcal{A})$: $v_1 = v_2 + v_3$")
    ax.legend(loc="upper left", fontsize=9)
    return fig


def figura_polar(U, sig, V, O, P):
    """Círculo unitário → P (estica nos eixos v_i) → O (isometria para Col(A))."""
    t = np.linspace(0, 2 * np.pi, 300)
    circ = np.vstack([np.cos(t), np.sin(t)])          # (2, M)
    elip = P @ circ
    fig = plt.figure(figsize=(13, 4.3))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(*circ, color="gray")
    for i, cor in ((0, "tab:purple"), (1, "tab:orange")):
        ax1.quiver(0, 0, *V[:, i], angles="xy", scale_units="xy", scale=1, color=cor,
                   label=rf"$\mathbf{{v}}_{i + 1}$")
    ax1.set_title(r"(a) círculo unitário em $\mathbb{R}^2$")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(*circ, color="gray", ls=":")
    ax2.plot(*elip, color="tab:blue")
    for i, cor in ((0, "tab:purple"), (1, "tab:orange")):
        ax2.quiver(0, 0, *(sig[i] * V[:, i]), angles="xy", scale_units="xy", scale=1,
                   color=cor, label=rf"$\sigma_{i + 1}\mathbf{{v}}_{i + 1}$")
    ax2.set_title(r"(b) $P = V\Sigma V^\top$: esticamento puro")
    for ax in (ax1, ax2):
        ax.set_aspect("equal")
        ax.set_xlim(-1.9, 1.9)
        ax.set_ylim(-1.9, 1.9)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    img = O @ elip                                     # = A @ circ
    a, b = np.meshgrid(np.linspace(-1.3, 1.3, 8), np.linspace(-1.3, 1.3, 8))
    plano = a[..., None] * U[:, 0] * 1.5 + b[..., None] * U[:, 1] * 1.5
    ax3.plot_surface(plano[..., 0], plano[..., 1], plano[..., 2], alpha=0.12, color="tab:blue")
    ax3.plot(*img, color="tab:blue")
    for i, cor in ((0, "tab:purple"), (1, "tab:orange")):
        ax3.quiver(0, 0, 0, *(sig[i] * U[:, i]), color=cor, arrow_length_ratio=0.1,
                   label=rf"$\sigma_{i + 1}\mathbf{{u}}_{i + 1}$")
    ax3.set_box_aspect(np.ptp(plano.reshape(-1, 3), axis=0))
    ax3.view_init(elev=25, azim=-50)
    ax3.set_title(r"(c) $O = UV^\top$: isometria para $\mathrm{Col}(\mathcal{A})$")
    ax3.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
def main() -> None:
    titulo("Questão 3 — Projeção, teorema espectral e SVD")
    np.set_printoptions(precision=6, suppress=True)
    A, y = A_mat, y_A

    # ---- A.1: pertinência a Col(A) e equações normais -----------------------
    print("\nA.1  Col(A) = {v : v1 - v2 - v3 = 0}")
    checar("n·a1 e n·a2 (n ⊥ colunas de A)", np.max(np.abs(N_COL @ A)), 1e-15)
    print(f"  n·y_A = {N_COL @ y}  (≠ 0  =>  y_A ∉ Col(A))")
    assert abs(N_COL @ y - 2.0) < 1e-15
    print(f"  rk(A) = {np.linalg.matrix_rank(A)}, rk([A|y]) = "
          f"{np.linalg.matrix_rank(np.column_stack([A, y]))}")
    S = A.T @ A
    b = A.T @ y
    print(f"  AᵀA =\n{S}\n  Aᵀy = {b}")
    checar("||AᵀA - exato||_max", np.max(np.abs(S - S_EXATO)), 1e-15)
    checar("||Aᵀy - exato||_max", np.max(np.abs(b - ATY_EXATO)), 1e-15)

    # ---- A.2: ŵ e projeção ---------------------------------------------------
    print("\nA.2  Solução de mínimos quadrados")
    w_solve = np.linalg.solve(S, b)
    w_lstsq = np.linalg.lstsq(A, y, rcond=None)[0]
    print(f"  ŵ (solve) = {w_solve}   ŵ (lstsq) = {w_lstsq}   exato = (5/3, 5/3)")
    checar("||ŵ_solve - (5/3, 5/3)||_inf", np.max(np.abs(w_solve - W_EXATO)), 1e-15)
    checar("||ŵ_lstsq - (5/3, 5/3)||_inf", np.max(np.abs(w_lstsq - W_EXATO)), 1e-14)
    yhat = A @ w_solve
    print(f"  ŷ = Aŵ = {yhat}   exato = (10/3, 5/3, 5/3)")
    checar("||ŷ - exato||_inf", np.max(np.abs(yhat - YHAT_EXATO)), 1e-14)
    checar("ŷ ∈ Col(A): |n·ŷ|", abs(N_COL @ yhat), 1e-14)

    # matriz de projeção Π (extra do notebook guia; P fica reservado à polar)
    Pi = A @ np.linalg.solve(S, A.T)
    print(f"  Π = A(AᵀA)⁻¹Aᵀ =\n{Pi}")
    checar("||Π - exato||_max", np.max(np.abs(Pi - PI_EXATO)), 1e-15)
    checar("||Π - (I - nnᵀ/3)||_max", np.max(np.abs(Pi - (np.eye(3) - np.outer(N_COL, N_COL) / 3))), 1e-15)
    checar("||Π² - Π||_max (idempotente)", np.max(np.abs(Pi @ Pi - Pi)), 1e-15)
    checar("||Π - Πᵀ||_max (simétrica)", np.max(np.abs(Pi - Pi.T)), 1e-15)
    checar("|tr(Π) - rk(A)|", abs(np.trace(Pi) - 2), 1e-15)

    # ---- A.3: resíduo e soma direta ---------------------------------------------
    print("\nA.3  Resíduo e decomposição y = ŷ + ê")
    for nome, w in (("solve", w_solve), ("lstsq", w_lstsq)):
        checar(f"||Aᵀê||_inf ({nome})", np.max(np.abs(A.T @ (y - A @ w))), 1e-14)
    e = y - yhat
    print(f"  ê = {e}   exato = (2/3)(1, -1, -1)")
    checar("||ê - exato||_inf", np.max(np.abs(e - E_EXATO)), 1e-15)
    checar("ê ∥ n: ||ê - (n·y/||n||²) n||_inf", np.max(np.abs(e - (N_COL @ y) / 3 * N_COL)), 1e-15)
    checar("|ŷᵀê|", abs(yhat @ e), 1e-14)
    checar("Pitágoras |‖y‖² - ‖ŷ‖² - ‖ê‖²|  (18 = 50/3 + 4/3)",
           abs(y @ y - yhat @ yhat - e @ e), 1e-13)

    # ---- B.1: decomposição espectral ---------------------------------------------
    print("\nB.1  S = AᵀA = QΛQᵀ")
    lam, Qn = np.linalg.eigh(S)            # ordem crescente
    lam, Qn = lam[::-1], Qn[:, ::-1]       # ordem decrescente, como no relatório
    Qn = Qn * np.sign(Qn[0])               # fixa o sinal: 1ª componente positiva
    print(f"  λ = {lam}   (exato: 3, 1)")
    print(f"  Q =\n{Qn}")
    checar("|λ - (3, 1)|", np.max(np.abs(lam - LAMBDA_EXATO)), 1e-15)
    checar("||Q - Q_exato||_max", np.max(np.abs(Qn - Q_EXATO)), 1e-15)
    checar("||QᵀQ - I||_max", np.max(np.abs(Qn.T @ Qn - np.eye(2))), 1e-15)
    checar("||QΛQᵀ - S||_max", np.max(np.abs(Qn @ np.diag(lam) @ Qn.T - S)), 1e-14)
    checar("raízes de λ² - 4λ + 3", np.max(np.abs(np.sort(np.roots([1, -4, 3])) - [1, 3])), 1e-15)

    # ---- B.2: definida positiva -----------------------------------------------------
    print("\nB.2  S ≻ 0")
    W = np.random.default_rng(42).normal(size=(10000, 2))
    quad = np.einsum("ij,jk,ik->i", W, S, W)                  # wᵀSw
    soma_q = W[:, 0] ** 2 + W[:, 1] ** 2 + (W[:, 0] + W[:, 1]) ** 2
    checar("wᵀSw = w1² + w2² + (w1+w2)² (relativo, 10⁴ w)", np.max(np.abs(quad - soma_q) / quad), 1e-14)
    razao = quad / np.sum(W ** 2, axis=1)
    print(f"  quociente de Rayleigh em 10⁴ w: [{razao.min():.6f}, {razao.max():.6f}] ⊂ [1, 3]")
    assert np.all(razao >= 1 - 1e-14) and np.all(razao <= 3 + 1e-14)
    print(f"  menores principais: {S[0, 0]:.0f} > 0,  det S = {np.linalg.det(S):.6f} > 0")

    # ---- B.3: números de condição ------------------------------------------------------
    print("\nB.3  Condicionamento")
    sigma = np.linalg.svd(A, compute_uv=False)
    kS, kA = np.linalg.cond(S), np.linalg.cond(A)
    print(f"  σ(A) = {sigma}  (exato: √3, 1)")
    print(f"  κ(S) = {kS:.15f}   κ(A) = {kA:.15f}   κ(A)² = {kA ** 2:.15f}")
    checar("|σ - (√3, 1)|", np.max(np.abs(sigma - np.sqrt(LAMBDA_EXATO))), 1e-15)
    checar("|σ² - λ(AᵀA)|", np.max(np.abs(sigma ** 2 - lam)), 1e-14)
    checar("|κ(S) - 3|", abs(kS - 3), 1e-14)
    checar("|κ(A) - √3|", abs(kA - np.sqrt(3)), 1e-14)
    checar("|κ(S) - κ(A)²|", abs(kS - kA ** 2), 1e-14)

    # ilustração: matriz de Läuchli, mal condicionada
    d = 1e-7
    L = np.array([[1.0, 1.0], [d, 0.0], [0.0, d]])
    w_ver = np.array([1.0, 2.0])
    r = np.array([-d, 1.0, 1.0]) / np.linalg.norm([-d, 1.0, 1.0])   # r ⟂ Col(L)
    yL = L @ w_ver + 0.5 * r                                         # solução exata = w_ver
    w_ne = np.linalg.solve(L.T @ L, L.T @ yL)
    w_ls = np.linalg.lstsq(L, yL, rcond=None)[0]
    Qq, Rq = np.linalg.qr(L)
    w_qr = np.linalg.solve(Rq, Qq.T @ yL)
    print(f"\n  Läuchli (δ = {d:g}): κ(L) = {np.linalg.cond(L):.2e}, "
          f"κ(LᵀL) = {np.linalg.cond(L.T @ L):.2e}")
    erros = {}
    for nome, w in (("equações normais", w_ne), ("lstsq (SVD)", w_ls), ("QR", w_qr)):
        erros[nome] = np.max(np.abs(w - w_ver))
        print(f"    erro de ŵ por {nome:17s}: {erros[nome]:.1e}")
    assert erros["equações normais"] > 1e-4 and max(erros["lstsq (SVD)"], erros["QR"]) < 1e-8

    # ---- C.1: SVD reduzida construída a partir de AᵀA ----------------------------------
    print("\nC.1  SVD reduzida A = UΣVᵀ (construída como no relatório)")
    sig = np.sqrt(lam)                     # σi = √λi(AᵀA)
    V = Qn                                 # vetores singulares à direita
    U = (A @ V) / sig                      # ui = A vi / σi  (divide cada coluna)
    Sig = np.diag(sig)
    print(f"  σ = {sig}\n  V =\n{V}\n  U =\n{U}")
    checar("|σ - (√3, 1)|", np.max(np.abs(sig - SIGMA_EXATO)), 1e-15)
    checar("||U - U_exato||_max", np.max(np.abs(U - U_EXATO)), 1e-15)
    checar("||UᵀU - I||_max", np.max(np.abs(U.T @ U - np.eye(2))), 1e-15)
    checar("||VᵀV - I||_max", np.max(np.abs(V.T @ V - np.eye(2))), 1e-15)
    checar("||UΣVᵀ - A||_max", np.max(np.abs(U @ Sig @ V.T - A)), 1e-15)
    # comparação com np.linalg.svd (sinais podem vir trocados aos pares ui, vi)
    Un, sn, Vtn = np.linalg.svd(A, full_matrices=False)
    sinais = np.sign(np.sum(Un * U, axis=0))
    print(f"  np.linalg.svd: σ = {sn}, sinais relativos das colunas = {sinais}")
    checar("|σ_svd - σ_construído|", np.max(np.abs(sn - sig)), 1e-15)
    checar("|σ_svd² - λ(AᵀA)| (Dica)", np.max(np.abs(sn ** 2 - np.linalg.eigvalsh(S)[::-1])), 1e-14)
    checar("||U_svd·sinais - U||_max", np.max(np.abs(Un * sinais - U)), 1e-15)
    checar("||V_svd·sinais - V||_max", np.max(np.abs(Vtn.T * sinais - V)), 1e-15)
    # extras: Col(A) = span{u1, u2} e mínimos quadrados via SVD
    checar("||UUᵀ - Π||_max (projeção sobre Col(A))", np.max(np.abs(U @ U.T - PI_EXATO)), 1e-15)
    w_svd = V @ ((U.T @ y) / sig)
    print(f"  ŵ = VΣ⁻¹Uᵀy = {w_svd}")
    checar("||VΣ⁻¹Uᵀy - (5/3, 5/3)||_inf", np.max(np.abs(w_svd - W_EXATO)), 1e-15)

    # ---- C.2: expansão em matrizes de posto 1 ------------------------------------------
    print("\nC.2  A = Σ σi ui viᵀ")
    termos = [sig[i] * np.outer(U[:, i], V[:, i]) for i in range(2)]
    for i, T in enumerate(termos):
        print(f"  σ{i + 1} u{i + 1} v{i + 1}ᵀ =\n{T}   (posto {np.linalg.matrix_rank(T)})")
        assert np.linalg.matrix_rank(T) == 1
    checar("||Σ σi ui viᵀ - A||_max", np.max(np.abs(sum(termos) - A)), 1e-15)

    # ---- D.1 / D.2: posto 1 e Eckart–Young–Mirsky ---------------------------------------
    print("\nD.1  Melhor aproximação de posto 1")
    A1 = termos[0]
    print(f"  Â(1) =\n{A1}")
    checar("||Â(1) - exato||_max", np.max(np.abs(A1 - A1_EXATO)), 1e-15)
    print("\nD.2  Erro na norma espectral")
    E = A - A1
    erro2 = np.linalg.norm(E, 2)
    print(f"  A - Â(1) =\n{E}\n  ||A - Â(1)||_2 = {erro2:.15f},  σ2 = {sn[1]:.15f}")
    checar("| ||A - Â(1)||_2 - σ2 | (Dica)", abs(erro2 - sn[1]), 1e-15)
    checar("| ||A - Â(1)||_2 - λmax(EᵀE)^½ |", abs(erro2 - np.sqrt(np.linalg.eigvalsh(E.T @ E)[-1])), 1e-15)
    checar("| ||A - Â(1)||_F - σ2 |", abs(np.linalg.norm(E, "fro") - sn[1]), 1e-15)
    # nenhuma matriz de posto 1 chega mais perto (10⁴ aleatórias, semente fixa)
    g = np.random.default_rng(42)
    Bs = np.einsum("ki,kj->kij", g.normal(size=(10000, 3)), g.normal(size=(10000, 2)))
    # e 2000 de posto 1 perto de Â(1): fatores σ1u1 e v1 levemente perturbados
    perto = np.einsum("ki,kj->kij", sig[0] * U[:, 0] + 0.05 * g.normal(size=(2000, 3)),
                      V[:, 0] + 0.05 * g.normal(size=(2000, 2)))
    Bs = np.concatenate([Bs, perto])
    dist = np.linalg.norm(A[None] - Bs, 2, axis=(1, 2))
    print(f"  menor ||A - B||_2 entre {len(Bs)} matrizes B (posto ≤ 1, incluindo perto de Â(1)): {dist.min():.6f}")
    assert np.all(dist >= sn[1] - 1e-12)

    # ---- D.3: decomposição polar ---------------------------------------------------------
    print("\nD.3  Polar A = OP")
    O = U @ V.T
    P = V @ Sig @ V.T
    print(f"  O = UVᵀ =\n{O}\n  P = VΣVᵀ =\n{P}")
    checar("||O - O_exato||_max", np.max(np.abs(O - O_EXATO)), 1e-15)
    checar("||P - P_exato||_max", np.max(np.abs(P - P_EXATO)), 1e-15)
    checar("||OᵀO - I||_max (colunas ortonormais)", np.max(np.abs(O.T @ O - np.eye(2))), 1e-15)
    checar("||P - Pᵀ||_max (simétrica)", np.max(np.abs(P - P.T)), 1e-15)
    autov_P = np.linalg.eigvalsh(P)
    print(f"  autovalores de P = {autov_P[::-1]}  (= σ: √3, 1 ≥ 0)")
    checar("|λ(P) - σ|", np.max(np.abs(autov_P[::-1] - sig)), 1e-15)
    checar("||OP - A||_max", np.max(np.abs(O @ P - A)), 1e-15)
    checar("||P² - AᵀA||_max (P = S^½)", np.max(np.abs(P @ P - S)), 1e-14)
    checar("||OOᵀ - Π||_max", np.max(np.abs(O @ O.T - PI_EXATO)), 1e-15)
    O_np, P_np = Un @ Vtn, Vtn.T @ np.diag(sn) @ Vtn
    checar("polar não depende dos sinais da SVD (O)", np.max(np.abs(O_np - O)), 1e-15)
    checar("polar não depende dos sinais da SVD (P)", np.max(np.abs(P_np - P)), 1e-15)
    x = g.normal(size=(1000, 2))
    checar("isometria: | ||Ox|| - ||x|| | (10³ x)",
           np.max(np.abs(np.linalg.norm(x @ O.T, axis=1) - np.linalg.norm(x, axis=1))), 1e-14)

    # ---- Figuras -------------------------------------------------------------------------
    fig = figura_projecao()
    print(f"\n  figura salva: {salvar_figura(fig, 'q3_projecao').name}")
    plt.close(fig)
    fig = figura_polar(U, sig, V, O, P)
    print(f"  figura salva: {salvar_figura(fig, 'q3_polar').name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
