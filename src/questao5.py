"""Questão 5 — Convergência do gradiente descendente e regressão logística.

Roda sozinho:  uv run python src/questao5.py

Partes: A (descida mais íngreme, L-suavidade, majorante e lema da descida),
B (análise modal), C (condicionamento e padronização) e D (logística).
Por enquanto só a Parte A está implementada.
"""

import matplotlib.pyplot as plt
import numpy as np

from comum import checar, rng, salvar_figura, titulo
from dados import X_data, y_prices
from questao2 import W_EXATO, matriz_projeto


# ---------------------------------------------------------------------------
# Função-teste da Parte A: mínimos quadrados do dataset D (com intercepto)
#   f(w) = ‖Xw − y‖²,  ∇f = 2Xᵀ(Xw − y),  ∇²f = 2XᵀX  (constante)
# ---------------------------------------------------------------------------
X = matriz_projeto(X_data)
y = y_prices


def f_mq(w):
    r = X @ w - y
    return r @ r


def grad_mq(w):
    return 2 * X.T @ (X @ w - y)


def gd(grad, w0, alpha, iters):
    """Gradiente descendente com passo fixo; devolve a trajetória (iters+1, d)."""
    W = np.empty((iters + 1, w0.size))
    W[0] = w0
    for k in range(iters):
        W[k + 1] = W[k] - alpha * grad(W[k])
    return W


# ---------------------------------------------------------------------------
# Figura da Parte A: f(w_k) − f* para vários passos α = c/L
# ---------------------------------------------------------------------------
def figura_passos(curvas, L):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for c, gap in curvas.items():
        ax.semilogy(np.maximum(gap, 1e-300), label=rf"$\alpha = {c}/L$")
    ax.set_xlabel("iteração $k$")
    ax.set_ylabel(r"$f(\mathbf{w}_k) - f^\ast$")
    ax.set_title(rf"GD em $f(\mathbf{{w}}) = \|X\mathbf{{w}} - \mathbf{{y}}\|^2$ (dados brutos), $L \approx {L:.0f}$")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    return fig


# ---------------------------------------------------------------------------
def parte_a() -> None:
    print("\nParte A — descida mais íngreme, L-suavidade, majorante e lema da descida")
    gen = rng()
    H = 2 * X.T @ X
    autoval, autovet = np.linalg.eigh(H)
    L = autoval[-1]
    f_star = f_mq(W_EXATO)
    print(f"  autovalores de ∇²f = 2XᵀX: {autoval}")
    print(f"  L = λmax = {L:.6f} · κ = {autoval[-1] / autoval[0]:.3e} · f* = {f_star:.6f}")

    # A.1: direção de maior descida
    w = gen.normal(size=3)
    g = grad_mq(w)
    V = gen.normal(size=(10_000, 3))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    u_star = -g / np.linalg.norm(g)
    checar("A.1: min_v ∇fᵀv ≥ −‖∇f‖ (10⁴ direções)",
           max(0.0, -np.linalg.norm(g) - np.min(V @ g)), 1e-9)
    checar("A.1: ∇fᵀu* = −‖∇f‖", abs(g @ u_star + np.linalg.norm(g)) / np.linalg.norm(g), 1e-15)
    a = 1e-6 / L                                              # passo pequeno
    queda = f_mq(w) - f_mq(w - a * g)
    checar("A.1: f(w − αg) = f(w) − α‖g‖² + O(α²) (relativo)",
           abs(queda - a * g @ g) / (a * g @ g), 1e-5)

    # A.2: constante de Lipschitz do gradiente = λmax (Hessiana constante e ⪰ 0)
    P1, P2 = gen.normal(size=(2, 10_000, 3)) * 5
    razoes = (np.linalg.norm((P1 - P2) @ H, axis=1)            # ∇f(x) − ∇f(y) = H(x − y)
              / np.linalg.norm(P1 - P2, axis=1))
    checar("A.2: ‖∇f(x) − ∇f(y)‖ ≤ L‖x − y‖ (10⁴ pares, folga relativa)",
           max(0.0, razoes.max() / L - 1), 1e-12)
    v1 = autovet[:, -1]
    razao_v1 = np.linalg.norm(grad_mq(w + v1) - grad_mq(w))
    checar("A.2: a razão atinge L na direção do autovetor de λmax",
           abs(razao_v1 - L) / L, 1e-12)
    checar("A.2: ‖∇²f‖₂ = λmax (Hessiana ⪰ 0)", abs(np.linalg.norm(H, 2) - L) / L, 1e-14)

    # A.3: majorante quadrático em 10⁴ pares
    folga = np.array([f_mq(x) + grad_mq(x) @ (z - x) + L / 2 * (z - x) @ (z - x) - f_mq(z)
                      for x, z in zip(P1, P2)])
    escala = np.array([L / 2 * (z - x) @ (z - x) for x, z in zip(P1, P2)])
    checar("A.3: f(y) ≤ f(x) + ∇f(x)ᵀ(y−x) + L/2‖y−x‖² (pior folga relativa)",
           max(0.0, -np.min(folga / escala)), 1e-12)
    # igualdade quando y − x é autovetor de λmax (a cota é justa)
    x0 = P1[0]
    z0 = x0 + 3 * v1
    exato = f_mq(x0) + grad_mq(x0) @ (z0 - x0) + L / 2 * 9
    checar("A.3: cota justa na direção de λmax (relativo)", abs(exato - f_mq(z0)) / f_mq(z0), 1e-12)

    # A.4: lema da descida
    w0 = np.zeros(3)
    curvas = {}
    for c in (0.5, 1, 1.9, 2, 2.05):
        alpha = c / L
        W = gd(grad_mq, w0, alpha, 300)
        fk = np.array([f_mq(wk) for wk in W])
        gk = np.array([grad_mq(wk) @ grad_mq(wk) for wk in W[:-1]])
        curvas[c] = fk - f_star
        if c < 2:
            cota = fk[:-1] - alpha * (1 - L * alpha / 2) * gk
            checar(f"A.4: α = {c}/L, f(w_k+1) ≤ f(w_k) − α(1 − Lα/2)‖∇f‖² (300 passos)",
                   max(0.0, np.max((fk[1:] - cota) / fk[:-1])), 1e-12)
            checar(f"A.4: α = {c}/L, nº de passos com f(w_k+1) ≥ f(w_k)",
                   float(np.sum(np.diff(fk) >= 0)), 0.5)
        else:
            print(f"  α = {c}/L: f(w_300) − f* = {fk[-1] - f_star:.3e}"
                  f" (f(w_0) − f* = {fk[0] - f_star:.3e})")
    # contraexemplo da recíproca: f(w) = (L/2)‖w‖² → w_{k+1} = (1 − αL) w_k
    for c in (2.0, 2.05, -0.1):
        alpha = c / L
        wq = v1.copy()
        fq = lambda u: L / 2 * u @ u                                   # noqa: E731
        w1 = wq - alpha * L * wq
        print(f"  contraexemplo (L/2)‖w‖², α = {c}/L: f(w1)/f(w0) = {fq(w1) / fq(wq):.4f}")
    checar("A.4: α = 2/L em (L/2)‖w‖² não decresce (razão = 1)",
           abs(fq(v1 - (2 / L) * L * v1) / fq(v1) - 1), 1e-15)

    fig = figura_passos(curvas, L)
    print(f"  figura: {salvar_figura(fig, 'q5_passos').name}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Padronização (convenção 1/N, para que H̃ = (1/N) X̃ᵀX̃ tenha diagonal unitária)
# ---------------------------------------------------------------------------
N = X_data.shape[0]
MU = X_data.mean(axis=0)
XC = X_data - MU                                         # dados centrados
S2 = np.sum(XC**2, axis=0) / N                            # s_j² (1/N)
Z = XC / np.sqrt(S2)                                      # X̃ = X_c D^{-1/2}
XZ = matriz_projeto(Z)                                    # [1 | z1 | z2]

# valores exatos (frações) usados no relatório
SXX_EXATO = np.array([[295 / 8, 59 / 4], [59 / 4, 1067 / 2]])   # X_cᵀX_c
R_EXATO = 59 / np.sqrt(314765)                           # correlação de Pearson
KAPPA_PAD_EXATO = (1 + R_EXATO) / (1 - R_EXATO)
C_LABELS = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 0.0])
LAMBDA_LOG = 0.1
ITERS = 2000


def T_mat():
    """w_original = T w̃: muda dos coeficientes padronizados para os originais."""
    s = np.sqrt(S2)
    T = np.eye(3)
    T[0, 1:] = -MU / s
    T[1, 1], T[2, 2] = 1 / s[0], 1 / s[1]
    return T


def mq(Xd, yd):
    """Perda de mínimos quadrados ‖Xw − y‖² e seu gradiente para a matriz Xd."""
    f = lambda w: np.sum((Xd @ w - yd) ** 2)               # noqa: E731
    g = lambda w: 2 * Xd.T @ (Xd @ w - yd)                 # noqa: E731
    return f, g


# ---------------------------------------------------------------------------
# Regressão logística (perda média + λ‖w‖², o bias também é penalizado)
# ---------------------------------------------------------------------------
def sigmoide(z):
    return 1 / (1 + np.exp(-z))


def logistica(Xd, c=C_LABELS, lam=LAMBDA_LOG):
    n = Xd.shape[0]

    def perda(w):
        z = Xd @ w
        # ln σ(z) = −log(1 + e^{−z}); ln(1 − σ(z)) = −log(1 + e^{z})  (forma estável)
        return np.mean(c * np.logaddexp(0, -z) + (1 - c) * np.logaddexp(0, z)) + lam * w @ w

    def grad(w):
        return Xd.T @ (sigmoide(Xd @ w) - c) / n + 2 * lam * w

    def hess(w):
        p = sigmoide(Xd @ w)
        return Xd.T @ (Xd * (p * (1 - p))[:, None]) / n + 2 * lam * np.eye(Xd.shape[1])

    L_suave = np.linalg.eigvalsh(Xd.T @ Xd)[-1] / (4 * n) + 2 * lam
    return perda, grad, hess, L_suave


def newton(grad, hess, w0, iters=50):
    w = w0.copy()
    for _ in range(iters):
        w = w - np.linalg.solve(hess(w), grad(w))
    return w


# ---------------------------------------------------------------------------
def parte_b() -> None:
    print("\nParte B — análise modal e passo de Chebyshev (A = 2XᵀX, dados brutos)")
    A = 2 * X.T @ X
    b = 2 * X.T @ y
    lam, Q = np.linalg.eigh(A)
    lmin, lmax = lam[0], lam[-1]
    kappa = lmax / lmin
    w_star = np.linalg.solve(A, b)
    checar("w* = solução de Aw = b = ŵ da Q2", np.max(np.abs(w_star - W_EXATO)), 1e-12)
    fq = lambda w: 0.5 * w @ A @ w - b @ w                 # noqa: E731
    f_star = fq(w_star)

    alpha = 2 / (lmax + lmin)
    rho = (kappa - 1) / (kappa + 1)
    print(f"  λ = {lam} · κ = {kappa:.6e}")
    print(f"  α* = 2/(λmax + λmin) = {alpha:.6e} · ρ* = (κ−1)/(κ+1) = {rho:.10f}")
    checar("ρ* = max_i |1 − α*λ_i|", abs(np.max(np.abs(1 - alpha * lam)) - rho), 1e-15)

    # minimax por varredura em α
    alphas = np.linspace(1e-9, 2.2 / lmax, 200_001)
    pior = np.max(np.abs(1 - alphas[:, None] * lam[None, :]), axis=1)
    i = np.argmin(pior)
    checar("varredura: argmin_α max_i|1 − αλ_i| ≈ α* (relativo)",
           abs(alphas[i] - alpha) / alpha, 1e-4)
    checar("max_i|1 − αλ_i| = max{1 − αλmin, αλmax − 1} (toda a grade)",
           np.max(np.abs(pior - np.maximum(1 - alphas * lmin, alphas * lmax - 1))), 1e-15)

    W = gd(lambda w: A @ w - b, np.zeros(3), alpha, ITERS)
    E = W - w_star
    rec = E[1:] - E[:-1] @ (np.eye(3) - alpha * A).T
    checar("B.1: e_{k+1} = (I − αA)e_k (2000 passos, relativo)",
           np.max(np.abs(rec)) / np.max(np.abs(E)), 1e-12)
    Et = E @ Q                                             # ẽ_k = Qᵀe_k (linhas)
    modal = Et[1:] - Et[:-1] * (1 - alpha * lam)
    checar("B.2: ẽ_{k+1,i} = (1 − αλ_i)ẽ_{k,i} (relativo)",
           np.max(np.abs(modal)) / np.max(np.abs(Et)), 1e-12)
    gap = np.array([fq(w) - f_star for w in W])
    gap_modal = 0.5 * np.sum(lam * Et**2, axis=1)
    checar("f(w_k) − f* = ½Σλ_i ẽ_{k,i}² (relativo)",
           np.max(np.abs(gap - gap_modal) / gap_modal[0]), 1e-12)
    k = np.arange(ITERS + 1)
    cota = rho ** (2 * k) * gap_modal[0]
    checar("B.4: ½Σλẽ² ≤ ρ*^{2k}(f(w0) − f*) (2000 passos, folga relativa)",
           max(0.0, np.max((gap_modal - cota) / cota)), 1e-10)
    print(f"  após {ITERS} passos: (f − f*)/(f0 − f*) = {gap_modal[-1] / gap_modal[0]:.4e}"
          f" · cota ρ*^4000 = {rho ** (2 * ITERS):.4e}")
    print(f"  iterações para reduzir f − f* por 1e-10: bruto ≈ {np.log(1e-10) / (2 * np.log(rho)):.0f}")


def parte_c() -> dict:
    print("\nParte C — condicionamento, padronização e Jacobi")
    checar("X_cᵀX_c = [[295/8, 59/4], [59/4, 1067/2]]", np.max(np.abs(XC.T @ XC - SXX_EXATO)), 1e-12)
    H = XC.T @ XC / N
    D_m12 = np.diag(1 / np.sqrt(S2))
    Ht = D_m12 @ H @ D_m12
    checar("H̃ = D^{-1/2} H D^{-1/2} = (1/N) X̃ᵀX̃", np.max(np.abs(Ht - Z.T @ Z / N)), 1e-15)
    checar("diag(H̃) = 1", np.max(np.abs(np.diag(Ht) - 1)), 1e-15)
    checar("H̃_12 = r = 59/√314765", abs(Ht[0, 1] - R_EXATO), 1e-15)
    pearson = np.sum(XC[:, 0] * XC[:, 1]) / np.sqrt(np.sum(XC[:, 0] ** 2) * np.sum(XC[:, 1] ** 2))
    checar("r = correlação de Pearson amostral", abs(pearson - R_EXATO), 1e-15)
    print(f"  s² (1/N) = {S2} · r = {R_EXATO:.6f}")

    A_bruto = 2 * X.T @ X
    A_pad = 2 * XZ.T @ XZ
    lam_b = np.linalg.eigvalsh(A_bruto)
    lam_p = np.linalg.eigvalsh(A_pad)
    k_b, k_p = lam_b[-1] / lam_b[0], lam_p[-1] / lam_p[0]
    k_c = np.linalg.cond(2 * XC.T @ XC)
    print(f"  autovalores 2XᵀX = {lam_b} → κ = {k_b:.4e}")
    print(f"  autovalores 2X̃ᵀX̃ = {lam_p} → κ = {k_p:.6f}")
    print(f"  (só centrado, sem bias: κ(2X_cᵀX_c) = {k_c:.4f})")
    checar("autovalores de 2X̃ᵀX̃ = 12(1−r), 12, 12(1+r)",
           np.max(np.abs(lam_p - 12 * np.array([1 - R_EXATO, 1, 1 + R_EXATO]))), 1e-13)
    checar("κ(2X̃ᵀX̃) = (1+r)/(1−r)", abs(k_p - KAPPA_PAD_EXATO), 1e-14)
    rho_p = (k_p - 1) / (k_p + 1)
    checar("ρ* padronizado = r", abs(rho_p - R_EXATO), 1e-15)

    # C.1: pior cosseno entre −∇f e −e (direção ao ótimo): 2√κ/(κ+1)
    lam, Q = np.linalg.eigh(A_bruto)
    e = Q[:, 0] / np.sqrt(lam[0]) + Q[:, -1] / np.sqrt(lam[-1])
    g = A_bruto @ e
    cosang = g @ e / (np.linalg.norm(g) * np.linalg.norm(e))
    checar("C.1: cos(∇f, e) = 2√κ/(κ+1) no ponto de energia igual",
           abs(cosang - 2 * np.sqrt(k_b) / (k_b + 1)), 1e-12)
    print(f"  ângulo entre −∇f e a direção do ótimo: {np.degrees(np.arccos(cosang)):.3f}°")

    # C.3: GD padronizado ≡ GD pré-condicionado (Jacobi) nos dados centrados
    yc = y - y.mean()
    _, g_c = mq(XC, yc)
    _, g_z = mq(Z, yc)
    alpha = 1 / np.linalg.eigvalsh(2 * Z.T @ Z)[-1]
    Wz = gd(g_z, np.zeros(2), alpha, 50)
    Dinv = np.diag(1 / S2)
    Wj = gd(lambda w: Dinv @ g_c(w), np.zeros(2), alpha, 50)
    checar("C.3: D^{-1/2}w̃_k = w_k do GD com M⁻¹ = D⁻¹ (50 passos, relativo)",
           np.max(np.abs(Wz / np.sqrt(S2) - Wj)) / np.max(np.abs(Wj)), 1e-13)
    checar("C.3: diag(H) = D (pré-condicionador de Jacobi)", np.max(np.abs(np.diag(H) - S2)), 1e-15)
    # com o bias: T leva w̃ em w e o pré-condicionador é TTᵀ (bloco D⁻¹ + acoplamento)
    T = T_mat()
    _, g_b = mq(X, y)
    _, g_p = mq(XZ, y)
    Wp = gd(g_p, np.zeros(3), alpha, 50)
    Wt = gd(lambda w: T @ T.T @ g_b(w), np.zeros(3), alpha, 50)
    checar("C.3 (com bias): T w̃_k = w_k do GD com P = TTᵀ (relativo)",
           np.max(np.abs(Wp @ T.T - Wt)) / np.max(np.abs(Wt)), 1e-12)
    checar("C.3 (com bias): bloco dos pesos de TTᵀ = D⁻¹",
           np.max(np.abs((T @ T.T)[1:, 1:] - Dinv)), 1e-15)

    # Dica (mínimos quadrados): 2000 iterações de GD, α = 1/L, bruto vs padronizado
    f_b, g_b = mq(X, y)
    f_p, g_p = mq(XZ, y)
    W_b = gd(g_b, np.zeros(3), 1 / lam_b[-1], ITERS)
    W_p = gd(g_p, np.zeros(3), 1 / lam_p[-1], ITERS)
    fstar = f_b(W_EXATO)
    gap_b = np.array([f_b(w) for w in W_b]) - fstar
    gap_p = np.array([f_p(w) for w in W_p]) - fstar
    checar("ótimo padronizado mapeado: T w̃* = ŵ da Q2",
           np.max(np.abs(T @ W_p[-1] - W_EXATO)), 1e-12)
    print(f"  MQ após {ITERS} its (α = 1/L): f − f* bruto = {gap_b[-1]:.4e}"
          f" · padronizado = {max(gap_p[-1], 0):.4e}")
    print(f"  ‖w_2000 − ŵ‖∞ bruto = {np.max(np.abs(W_b[-1] - W_EXATO)):.4e}"
          f" · padronizado (em coord. originais) = {np.max(np.abs(T @ W_p[-1] - W_EXATO)):.4e}")
    k_tol = int(np.argmax(gap_p < 1e-12 * gap_p[0]))
    print(f"  padronizado: f − f* < 1e-12·(f0 − f*) já na iteração {k_tol}")
    return dict(W_b=W_b, W_p_orig=W_p @ T.T, gap_b=gap_b, gap_p=gap_p, k_b=k_b, k_p=k_p)


def parte_d() -> dict:
    print("\nParte D — regressão logística (z-score, λ = 0,1)")
    perda, grad, hess, Ls = logistica(XZ)
    gen = rng()
    # D.1 / D.3: derivadas conferidas por diferenças centrais
    erro_g, erro_h, menor_aut = 0.0, 0.0, np.inf
    h = 1e-5
    for w in gen.normal(size=(200, 3)) * 2:
        gd_ = np.array([(perda(w + h * e) - perda(w - h * e)) / (2 * h) for e in np.eye(3)])
        hd_ = np.array([(grad(w + h * e) - grad(w - h * e)) / (2 * h) for e in np.eye(3)])
        erro_g = max(erro_g, np.max(np.abs(gd_ - grad(w))))
        erro_h = max(erro_h, np.max(np.abs(hd_ - hess(w))))
        menor_aut = min(menor_aut, np.linalg.eigvalsh(hess(w))[0])
    checar("D.1: ∇L analítico vs diferença central (200 pontos)", erro_g, 1e-9)
    checar("D.3: ∇²L analítico vs diferença do gradiente (200 pontos)", erro_h, 1e-9)
    checar("D.3: λmin(∇²L) ≥ 2λ = 0,2 (200 pontos)", max(0.0, 2 * LAMBDA_LOG - menor_aut), 1e-15)
    print(f"  menor autovalor observado da Hessiana = {menor_aut:.6f} (≥ 0,2)")
    checar("σ'(z) = σ(1 − σ) (dif. central em 100 pontos)",
           np.max(np.abs((sigmoide(np.linspace(-6, 6, 100) + h) - sigmoide(np.linspace(-6, 6, 100) - h))
                         / (2 * h) - sigmoide(np.linspace(-6, 6, 100)) * (1 - sigmoide(np.linspace(-6, 6, 100))))),
           1e-10)

    # D.4: GD com α = 1/L, w0 = 0, 2000 iterações
    alpha = 1 / Ls
    W = gd(grad, np.zeros(3), alpha, ITERS)
    w_hat = W[-1]
    w_newton = newton(grad, hess, np.zeros(3))
    print(f"  L (suavidade) = λmax(X̃ᵀX̃)/(4N) + 2λ = {Ls:.6f} → α = 1/L = {alpha:.6f}")
    print(f"  ŵ (GD, {ITERS} its) = {w_hat}")
    checar("‖∇L(ŵ)‖∞ após 2000 iterações", np.max(np.abs(grad(w_hat))), 1e-12)
    checar("ŵ (GD) = ŵ (Newton, referência)", np.max(np.abs(w_hat - w_newton)), 1e-12)
    p = sigmoide(XZ @ w_hat)
    pred = (p >= 0.5).astype(float)
    acc = np.mean(pred == C_LABELS)
    print("  amostra   c   P(c=1|x)   ĉ")
    for i in range(N):
        print(f"     {i + 1}      {int(C_LABELS[i])}   {p[i]:.4f}     {int(pred[i])}")
    print(f"  acurácia de treino = {acc:.4f} · L(ŵ) = {perda(w_hat):.6f}")
    print(f"  ŵ em coordenadas originais (T ŵ) = {T_mat() @ w_hat}")
    gaps = np.array([perda(w) for w in W]) - perda(w_newton)
    mu = 2 * LAMBDA_LOG
    k = np.arange(ITERS + 1)
    checar("convergência linear: L(w_k) − L* ≤ (1 − μ/L)^k (L(w0) − L*)",
           max(0.0, np.max(gaps - (1 - mu / Ls) ** k * gaps[0])), 1e-15)

    # D.3: dados separáveis (x1 > 7,5 separa as classes) e λ = 0
    ws = np.array([-(7.5 - MU[0]) / np.sqrt(S2[0]), 1.0, 0.0])
    margens = (2 * C_LABELS - 1) * (XZ @ ws)
    checar("separável: (2c − 1)·w_sᵀx_n > 0 para todo n", max(0.0, -margens.min()), 1e-15)
    perda0, grad0, _, Ls0 = logistica(XZ, lam=0.0)
    normas = [np.linalg.norm(gd(grad0, np.zeros(3), 1 / Ls0, it)[-1]) for it in (10**2, 10**3, 10**4, 10**5)]
    print(f"  λ = 0: ‖w_k‖ para k = 1e2, 1e3, 1e4, 1e5: {np.round(normas, 3)}")
    print(f"  λ = 0: perda em t·w_s para t = 1, 10, 100: "
          f"{[float(f'{perda0(t * ws):.3e}') for t in (1, 10, 100)]}")

    # Dica (logística): bruto vs padronizado, 2000 its, α = 1/L de cada problema
    perda_b, grad_b, hess_b, Ls_b = logistica(X)
    W_b = gd(grad_b, np.zeros(3), 1 / Ls_b, ITERS)
    w_b_star = newton(grad_b, hess_b, np.zeros(3))
    gaps_b = np.array([perda_b(w) for w in W_b]) - perda_b(w_b_star)
    p_b = sigmoide(X @ W_b[-1])
    print(f"  bruto: L = {Ls_b:.3f}, α = {1 / Ls_b:.3e}; após {ITERS} its L − L* = {gaps_b[-1]:.4e}"
          f" (padronizado: {max(gaps[-1], 0):.1e})")
    print(f"  bruto: w_2000 = {W_b[-1]} · w* (Newton) = {w_b_star}")
    print(f"  bruto: acurácia após 2000 its = {np.mean((p_b >= 0.5) == C_LABELS):.4f}")
    print(f"  κ(∇²L) em w*: bruto = {np.linalg.cond(hess_b(w_b_star)):.4e}"
          f" · padronizado = {np.linalg.cond(hess(w_newton)):.4f}")
    return dict(gaps=gaps, gaps_b=gaps_b)


def figura_bruto_padronizado(c, d):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    # (a) trajetórias em (w1, w2) sobre as curvas de nível do perfil min_{w0} f
    ax = axs[0]
    a1 = np.linspace(-0.1, 0.65, 300)
    a2 = np.linspace(-0.06, 0.1, 300)
    G1, G2 = np.meshgrid(a1, a2)
    yc = y - y.mean()
    R = (XC[:, 0, None, None] * G1 + XC[:, 1, None, None] * G2) - yc[:, None, None]
    perfil = np.sum(R**2, axis=0)
    ax.contour(G1, G2, np.log10(perfil - perfil.min() + 1e-3), levels=20, cmap="Greys", linewidths=0.7)
    Wb, Wp = c["W_b"], c["W_p_orig"]
    ax.plot(Wb[:, 1], Wb[:, 2], ".-", ms=2, lw=0.6, color="tab:red", label="bruto (2000 its)")
    ax.plot(Wp[:40, 1], Wp[:40, 2], "o-", ms=3, lw=1, color="tab:blue", label="padronizado")
    ax.plot(W_EXATO[1], W_EXATO[2], "k*", ms=12, label=r"$\hat{\mathbf{w}}$ (Q2)")
    ax.set_xlabel("$w_1$ (área)")
    ax.set_ylabel("$w_2$ (idade)")
    ax.set_title("(a) Trajetórias (coordenadas originais)")
    ax.legend(fontsize=8)
    # (b) mínimos quadrados
    ax = axs[1]
    mant, expo = f"{c['k_b']:.2e}".split("e")
    ax.semilogy(np.maximum(c["gap_b"], 1e-17), color="tab:red",
                label=rf"bruto, $\kappa \approx {mant.replace('.', '{,}')}\times10^{{{int(expo)}}}$")
    ax.semilogy(np.maximum(c["gap_p"], 1e-17), color="tab:blue",
                label=rf"padronizado, $\kappa \approx {c['k_p']:.3f}$".replace(".", "{,}"))
    ax.set_xlabel("iteração $k$")
    ax.set_ylabel(r"$f(\mathbf{w}_k) - f^\ast$")
    ax.set_title(r"(b) Mínimos quadrados, $\alpha = 1/L$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    # (c) logística
    ax = axs[2]
    ax.semilogy(np.maximum(d["gaps_b"], 1e-17), color="tab:red", label="bruto")
    ax.semilogy(np.maximum(d["gaps"], 1e-17), color="tab:blue", label="padronizado")
    ax.set_xlabel("iteração $k$")
    ax.set_ylabel(r"$L(\mathbf{w}_k) - L^\ast$")
    ax.set_title(r"(c) Logística ($\lambda = 0{,}1$), $\alpha = 1/L$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig


def main() -> None:
    titulo("Questão 5 — Convergência do GD e regressão logística")
    parte_a()
    parte_b()
    c = parte_c()
    d = parte_d()
    fig = figura_bruto_padronizado(c, d)
    print(f"  figura: {salvar_figura(fig, 'q5_bruto_padronizado').name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
