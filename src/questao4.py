"""Questão 4 — Gradiente, Hessiana, vales planos e Ridge.

Roda sozinho:  uv run python src/questao4.py

Partes: A (gradiente e derivada direcional), B (Jacobiano e Hessiana),
C (núcleo de B e vale de ótimos), D (Ridge) e E (diferenças finitas).
"""

import matplotlib.pyplot as plt
import numpy as np

from comum import checar, rng, salvar_figura, titulo
from dados import B_mat, y_B

# ---------------------------------------------------------------------------
# Valores exatos obtidos à mão no relatório
# ---------------------------------------------------------------------------
BETA0 = np.array([1.0, 1.0, 1.0])
L0_EXATO = 6.0
GRAD0_EXATO = np.array([6.0, 10.0, 16.0])
NORMA_GRAD0_EXATA = 14 * np.sqrt(2)                     # sqrt(392)
USTAR_EXATO = -np.array([3.0, 5.0, 8.0]) / (7 * np.sqrt(2))

BTB_EXATO = np.array([[5.0, 2.0, 7.0], [2.0, 5.0, 7.0], [7.0, 7.0, 14.0]])
BTY_EXATO = np.array([11.0, 9.0, 20.0])
AUTOVAL_H_EXATO = np.array([0.0, 6.0, 42.0])            # de 2BᵀB, ordem crescente
POLI_H_EXATO = np.array([1.0, -48.0, 252.0, 0.0])       # λ³ − 48λ² + 252λ

N_VEC = np.array([1.0, 1.0, -1.0])                      # Bn = 0
BETA_STAR = np.array([37.0, 23.0, 0.0]) / 21            # solução com β3 = 0
BETA_MIN = np.array([17.0, 3.0, 20.0]) / 21             # norma mínima (⟂ n)
L_STAR_EXATO = 16 / 21

LAMBDA = 1.0
AUTOVAL_HR_EXATO = np.array([2.0, 8.0, 44.0])           # de 2(BᵀB + I)
BETA_RIDGE = np.array([31.0, 9.0, 40.0]) / 44
LR_EXATO = 49 / 22
H_FD = 1e-5


# ---------------------------------------------------------------------------
# Perda, gradiente e Hessiana
# ---------------------------------------------------------------------------
def perda(beta, B=B_mat, y=y_B):
    r = B @ beta - y
    return r @ r


def perda_ridge(beta, lam=LAMBDA):
    return perda(beta) + lam * beta @ beta


def gradiente_termo_a_termo(beta):
    """As três derivadas parciais da Parte A.1, escritas resíduo por resíduo."""
    b1, b2, b3 = beta
    r1 = 2 * b1 + b2 + 3 * b3 - 5
    r2 = 2 * b2 + 2 * b3 - 2
    r3 = b1 + b3 - 1
    return np.array([2 * (2 * r1 + r3),
                     2 * (r1 + 2 * r2),
                     2 * (3 * r1 + 2 * r2 + r3)])


def gradiente(beta, B=B_mat, y=y_B):
    return 2 * B.T @ (B @ beta - y)


def gradiente_ridge(beta, lam=LAMBDA):
    return gradiente(beta) + 2 * lam * beta


def grad_dif_central(f, beta, h):
    """(f(β + h e_j) − f(β − h e_j)) / 2h, para cada j (vetorizado nas direções)."""
    E = np.eye(beta.size)
    return np.array([(f(beta + h * e) - f(beta - h * e)) / (2 * h) for e in E])


def perda_quartica(beta):
    """Função de contraste não quadrática: ‖Bβ − y‖⁴ (tem erro de truncamento)."""
    return perda(beta) ** 2


def gradiente_quartica(beta):
    return 2 * perda(beta) * gradiente(beta)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def figura_vale(t, L_vale, LR_vale):
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(t, L_vale, lw=2.5, color="tab:blue",
            label=r"$L(\beta^\ast + t\,\mathbf{n})$ (sem regularização)")
    ax.plot(t, LR_vale, lw=2.5, color="tab:red",
            label=r"$L_\lambda(\beta_\lambda + t\,\mathbf{n})$, $\lambda = 1$")
    ax.plot(t, LR_EXATO + LAMBDA * (N_VEC @ N_VEC) * t**2, "k:", lw=1.2,
            label=r"$\frac{49}{22} + \lambda\|\mathbf{n}\|_2^2\,t^2$")
    ax.axhline(L_STAR_EXATO, color="tab:blue", lw=0.6, ls="--")
    ax.set_xlabel("$t$")
    ax.set_ylabel("perda")
    ax.set_title(r"Corte na direção do núcleo $\mathbf{n} = (1, 1, -1)$")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    return fig


def figura_dif_finitas(hs, erro_quad, erro_quart):
    eps = np.finfo(float).eps
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.loglog(hs, erro_quad, "o-", color="tab:blue", label=r"$L$ (quadrática)")
    ax.loglog(hs, erro_quart, "s-", color="tab:orange", label=r"$L^2$ (quártica, contraste)")
    ax.loglog(hs, eps * L0_EXATO / hs, "k:", label=r"$\varepsilon_{maq}\,|L(\beta_0)|/h$")
    ax.axvline(H_FD, color="gray", lw=0.8, ls="--")
    ax.text(H_FD * 0.6, 1e-1, "$h = 10^{-5}$", color="gray", fontsize=9)
    ax.set_xlabel("$h$")
    ax.set_ylabel(r"$\|\nabla_{\mathrm{dif}} - \nabla\|_\infty$ / escala")
    ax.set_title(r"Diferença central em $\beta_0$: truncamento vs. arredondamento")
    ax.invert_xaxis()
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    return fig


# ---------------------------------------------------------------------------
def main() -> None:
    titulo("Questão 4 — Gradiente, Hessiana, vales planos e Ridge")
    B, y = B_mat, y_B
    gen = rng()

    # ----------------------------------------------------------- Parte A
    print("\nParte A — gradiente e derivada direcional")
    checar("b3 = b1 + b2 (colunas de B)", np.max(np.abs(B[:, 2] - B[:, 0] - B[:, 1])), 1e-15)
    L0, g0 = perda(BETA0), gradiente(BETA0)
    print(f"  L(β0) = {L0:.4f} · ∇L(β0) = {g0}")
    checar("|L(β0) − 6|", abs(L0 - L0_EXATO), 1e-15)
    checar("‖∇L(β0) − (6, 10, 16)‖∞", np.max(np.abs(g0 - GRAD0_EXATO)), 1e-14)

    pts = gen.normal(size=(1000, 3)) * 3
    dif = max(np.max(np.abs(gradiente_termo_a_termo(b) - gradiente(b))) for b in pts)
    checar("termo a termo vs 2Bᵀ(Bβ − y) (10³ pontos)", dif, 1e-12)

    ng = np.linalg.norm(g0)
    ustar = -g0 / ng
    checar("‖∇L(β0)‖ − 14√2", abs(ng - NORMA_GRAD0_EXATA), 1e-13)
    checar("u* vs −(3, 5, 8)/(7√2)", np.max(np.abs(ustar - USTAR_EXATO)), 1e-15)
    print(f"  taxa instantânea D_u* L(β0) = −‖∇L‖ = {-ng:.6f}")

    # D_v L = ∇Lᵀv: g(h) = L(β0 + h v) é quadrática em h, a diferença central é exata
    V = gen.normal(size=(10_000, 3))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    h = 1e-3
    Dv = np.array([(perda(BETA0 + h * v) - perda(BETA0 - h * v)) / (2 * h) for v in V])
    checar("D_v L(β0) = ∇Lᵀv (10⁴ direções unitárias)", np.max(np.abs(Dv - V @ g0)), 1e-9)
    checar("Cauchy–Schwarz: min_v D_v L ≥ −‖∇L‖", max(0.0, -ng - np.min(V @ g0)), 1e-12)
    print(f"  menor D_v L entre 10⁴ direções = {np.min(V @ g0):.4f}  (≥ {-ng:.4f})")

    # ----------------------------------------------------------- Parte B
    print("\nParte B — Jacobiano, Hessiana e convexidade")
    res = lambda b: B @ b - y                                  # noqa: E731
    J = np.array([(res(BETA0 + e) - res(BETA0 - e)) / 2 for e in np.eye(3)])  # J_ij = ∂r_j/∂β_i
    checar("Jacobiano (denominator layout) = Bᵀ", np.max(np.abs(J - B.T)), 1e-14)
    checar("regra da cadeia: 2 J r(β0) = ∇L(β0)", np.max(np.abs(2 * J @ res(BETA0) - g0)), 1e-14)

    BtB = B.T @ B
    H = 2 * BtB
    checar("BᵀB vs exata", np.max(np.abs(BtB - BTB_EXATO)), 1e-15)
    Hdif = np.array([(gradiente(BETA0 + e) - gradiente(BETA0 - e)) / 2 for e in np.eye(3)])
    checar("Hessiana por diferenças do gradiente = 2BᵀB", np.max(np.abs(Hdif - H)), 1e-13)
    quad = np.einsum("ni,ij,nj->n", pts, H, pts)
    checar("vᵀ(2BᵀB)v = 2‖Bv‖² (10³ vetores)",
           np.max(np.abs(quad - 2 * np.sum((pts @ B.T) ** 2, axis=1))), 1e-11)

    lam_H = np.linalg.eigvalsh(H)
    print(f"  autovalores de 2BᵀB = {lam_H}")
    checar("autovalores de 2BᵀB vs (0, 6, 42)", np.max(np.abs(lam_H - AUTOVAL_H_EXATO)), 1e-13)
    checar("polinômio característico λ³ − 48λ² + 252λ",
           np.max(np.abs(np.poly(H) - POLI_H_EXATO)), 1e-11)

    # ----------------------------------------------------------- Parte C
    print("\nParte C — núcleo de B e vale de ótimos")
    checar("Bn = 0", np.max(np.abs(B @ N_VEC)), 1e-15)
    _, sv, Vt = np.linalg.svd(B)
    print(f"  valores singulares de B = {sv}  →  rk(B) = {np.linalg.matrix_rank(B)}")
    n_svd = Vt[-1] / Vt[-1, 0]
    checar("vetor singular de σ3 ≈ 0 é paralelo a n", np.max(np.abs(n_svd - N_VEC)), 1e-14)
    checar("BᵀBβ* = Bᵀy (β* = (37, 23, 0)/21)", np.max(np.abs(BtB @ BETA_STAR - B.T @ y)), 1e-14)
    checar("Bᵀy vs (11, 9, 20)", np.max(np.abs(B.T @ y - BTY_EXATO)), 1e-15)
    w_lstsq = np.linalg.lstsq(B, y, rcond=None)[0]
    checar("lstsq = norma mínima (17, 3, 20)/21", np.max(np.abs(w_lstsq - BETA_MIN)), 1e-14)

    t = np.linspace(-2, 2, 401)
    caminho = BETA_STAR + t[:, None] * N_VEC
    L_vale = np.array([perda(b) for b in caminho])
    G_vale = np.array([gradiente(b) for b in caminho])
    checar("max_t ‖∇L(β* + tn)‖∞, t ∈ [−2, 2]", np.max(np.abs(G_vale)), 1e-13)
    checar("max_t |L(β* + tn) − 16/21|", np.max(np.abs(L_vale - L_STAR_EXATO)), 1e-14)

    # ----------------------------------------------------------- Parte D
    print("\nParte D — Ridge (λ = 1)")
    HR = 2 * (BtB + LAMBDA * np.eye(3))
    gR = gradiente_ridge(BETA0)
    gR_dif = grad_dif_central(perda_ridge, BETA0, H_FD)
    checar("∇L_λ = 2Bᵀ(Bβ − y) + 2λβ (dif. central)", np.max(np.abs(gR - gR_dif)), 1e-9)
    HRdif = np.array([(gradiente_ridge(BETA0 + e) - gradiente_ridge(BETA0 - e)) / 2
                      for e in np.eye(3)])
    checar("Hessiana Ridge = 2(BᵀB + λI)", np.max(np.abs(HRdif - HR)), 1e-13)
    lam_HR = np.linalg.eigvalsh(HR)
    print(f"  autovalores de 2(BᵀB + I) = {lam_HR}")
    checar("autovalores vs (2, 8, 44)", np.max(np.abs(lam_HR - AUTOVAL_HR_EXATO)), 1e-13)
    checar("μ_i − 2λ ≥ 0 (menor autovalor)", max(0.0, 2 * LAMBDA - lam_HR.min() - 1e-13), 1e-15)

    beta_r = np.linalg.solve(BtB + LAMBDA * np.eye(3), B.T @ y)
    print(f"  β_λ = {beta_r}")
    checar("β_λ vs (31, 9, 40)/44", np.max(np.abs(beta_r - BETA_RIDGE)), 1e-15)
    checar("∇L_λ(β_λ) = 0", np.max(np.abs(gradiente_ridge(beta_r))), 1e-13)
    checar("L_λ(β_λ) vs 49/22", abs(perda_ridge(beta_r) - LR_EXATO), 1e-14)
    checar("β_λ ⟂ n", abs(beta_r @ N_VEC), 1e-15)
    # minimizador único: L_λ(β_λ + d) − L_λ(β_λ) = dᵀ(BᵀB + λI)d > 0
    D = gen.normal(size=(10_000, 3))
    ganho = np.array([perda_ridge(beta_r + d) for d in D]) - perda_ridge(beta_r)
    checar("L_λ(β_λ + d) − L_λ(β_λ) = dᵀ(BᵀB+λI)d (10⁴ d)",
           np.max(np.abs(ganho - np.einsum("ni,ij,nj->n", D, BtB + np.eye(3), D))), 1e-11)
    print(f"  menor aumento observado = {ganho.min():.3e} > 0")
    b_peq = np.linalg.solve(BtB + 1e-8 * np.eye(3), B.T @ y)
    checar("β_λ → norma mínima quando λ → 0 (λ = 1e-8)", np.max(np.abs(b_peq - BETA_MIN)), 1e-6)

    # ----------------------------------------------------------- Parte E
    print("\nParte E — diferenças finitas (h = 1e-5)")
    g_dif = grad_dif_central(perda, BETA0, H_FD)
    erro_fd = np.max(np.abs(g_dif - g0))
    print(f"  ∇L dif. central = {g_dif}")
    checar("max |∇L analítico − dif. central| (h = 1e-5)", erro_fd, 1e-9)

    caminho_r = beta_r + t[:, None] * N_VEC
    LR_vale = np.array([perda_ridge(b) for b in caminho_r])
    checar("L_λ(β_λ + tn) = 49/22 + λ‖n‖²t²",
           np.max(np.abs(LR_vale - LR_EXATO - LAMBDA * 3 * t**2)), 1e-13)
    dt = t[1] - t[0]
    curv = (LR_vale[2:] - 2 * LR_vale[1:-1] + LR_vale[:-2]) / dt**2
    curv0 = (L_vale[2:] - 2 * L_vale[1:-1] + L_vale[:-2]) / dt**2
    checar("curvatura de L_λ ao longo de n = 2λ‖n‖² = 6", np.max(np.abs(curv - 6)), 1e-8)
    checar("curvatura de L ao longo de n = 0", np.max(np.abs(curv0)), 1e-8)

    print("\n   t     L(β*+tn)   L_λ(β_λ+tn)")
    for tt in (-2, -1, 0, 1, 2):
        i = np.argmin(np.abs(t - tt))
        print(f"  {tt:+d}   {L_vale[i]:.6f}   {LR_vale[i]:.6f}")

    # varredura em h: quadrática (sem truncamento) vs quártica (com truncamento O(h²))
    hs = 10.0 ** -np.arange(0, 14)
    g4 = gradiente_quartica(BETA0)
    erro_quad = np.array([np.max(np.abs(grad_dif_central(perda, BETA0, hh) - g0)) for hh in hs])
    erro_quart = np.array([np.max(np.abs(grad_dif_central(perda_quartica, BETA0, hh) - g4))
                           for hh in hs]) / L0_EXATO          # mesma escala de L
    checar("quadrática: erro com h = 1 (truncamento nulo)", erro_quad[0], 1e-13)
    print("    h        erro (L)     erro (L²)/L(β0)")
    for hh, a, b in zip(hs, erro_quad, erro_quart):
        print(f"  {hh:7.0e}  {a:10.2e}  {b:10.2e}")

    fig = figura_vale(t, L_vale, LR_vale)
    print(f"  figura: {salvar_figura(fig, 'q4_vale').name}")
    plt.close(fig)
    fig = figura_dif_finitas(hs, np.maximum(erro_quad, 1e-17), np.maximum(erro_quart, 1e-17))
    print(f"  figura: {salvar_figura(fig, 'q4_dif_finitas').name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
