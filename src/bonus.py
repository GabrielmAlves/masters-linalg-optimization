"""Questão bônus — Subgradientes, operador proximal, ISTA e FISTA (Lasso).

Roda sozinho:  uv run python src/bonus.py

Problema: min F(w) = f(w) + g(w), com f(w) = ½‖Xw − y‖² e g(w) = λ‖w‖₁.
Partes: 1 (subdiferencial de |x|), 2 (prox da ℓ1 = soft-thresholding),
3 (ISTA e FISTA) e 4 (recuperação do suporte em dados sintéticos).
"""

import matplotlib.pyplot as plt
import numpy as np

from comum import checar, rng, salvar_figura, titulo

# ---------------------------------------------------------------------------
# Configuração do experimento (N, d e w_true vêm do enunciado; o resto é nosso)
# ---------------------------------------------------------------------------
N, D = 50, 10
W_TRUE = np.array([3.0, -2.0, 1.5, 0, 0, 0, 0, 0, 0, 0])
SIGMA = 0.5            # desvio-padrão do ruído
LAMBDA = 10.0          # peso da ℓ1 (≈ σ·sqrt(2N ln d) ≈ 7,6, arredondado para cima)
T_ITERS = 500          # iterações mostradas na comparação ISTA × FISTA


def gerar_dados(semente=None):
    g = rng() if semente is None else rng(semente)
    X = g.standard_normal((N, D))
    y = X @ W_TRUE + SIGMA * g.standard_normal(N)
    return X, y


# ---------------------------------------------------------------------------
# Objetivo, prox e algoritmos
# ---------------------------------------------------------------------------
def soft(v, limiar):
    """S_limiar(v) = sign(v) · max(|v| − limiar, 0), componente a componente."""
    return np.sign(v) * np.maximum(np.abs(v) - limiar, 0.0)


def objetivo(X, y, w, lam):
    r = X @ w - y
    return 0.5 * r @ r + lam * np.sum(np.abs(w))


def ista(X, y, lam, iters, w0=None):
    """w_{t+1} = S_{λ/L}(w_t − Xᵀ(Xw_t − y)/L). Devolve todos os iterados."""
    L = np.linalg.eigvalsh(X.T @ X)[-1]
    w = np.zeros(X.shape[1]) if w0 is None else w0.copy()
    W = [w]
    for _ in range(iters):
        w = soft(w - X.T @ (X @ w - y) / L, lam / L)
        W.append(w)
    return np.array(W)


def fista(X, y, lam, iters, w0=None):
    """ISTA aplicado ao ponto extrapolado z_k (Beck & Teboulle, 2009)."""
    L = np.linalg.eigvalsh(X.T @ X)[-1]
    w = np.zeros(X.shape[1]) if w0 is None else w0.copy()
    z, t = w.copy(), 1.0
    W = [w]
    for _ in range(iters):
        w_novo = soft(z - X.T @ (X @ z - y) / L, lam / L)
        t_novo = (1 + np.sqrt(1 + 4 * t**2)) / 2
        z = w_novo + ((t - 1) / t_novo) * (w_novo - w)
        w, t = w_novo, t_novo
        W.append(w)
    return np.array(W)


def otimo(X, y, lam, iters=20000):
    """Referência: FISTA longo seguido de ISTA (monótono) para polir."""
    w = fista(X, y, lam, iters)[-1]
    return ista(X, y, lam, 2000, w0=w)[-1]


# ---------------------------------------------------------------------------
# Parte 1 — subdiferencial de |x|
# ---------------------------------------------------------------------------
def parte_1():
    titulo("Bônus · Parte 1 — subdiferencial de |x|")
    xs = np.linspace(-3, 3, 6001)
    # em x0 ≠ 0, a única inclinação de suporte é sign(x0)
    for x0 in (-1.5, 0.7):
        s = np.sign(x0)
        checar(f"|x| ≥ |x0| + sign(x0)(x − x0) para x0 = {x0}",
               max(0.0, -np.min(np.abs(xs) - abs(x0) - s * (xs - x0))), 1e-15)
        for s_ruim in (s - 0.01, s + 0.01):
            assert np.min(np.abs(xs) - abs(x0) - s_ruim * (xs - x0)) < 0
    # em 0, toda s ∈ [−1, 1] é subgradiente e nenhuma fora disso
    for s in np.linspace(-1, 1, 201):
        assert np.min(np.abs(xs) - s * xs) >= 0
    for s in (-1.01, 1.01):
        assert np.min(np.abs(xs) - s * xs) < 0
    print("  ∂|x|(0) = [−1, 1] confirmado em 201 inclinações; ±1,01 falham")


# ---------------------------------------------------------------------------
# Parte 2 — prox da ℓ1
# ---------------------------------------------------------------------------
def parte_2():
    titulo("Bônus · Parte 2 — operador proximal e soft-thresholding")
    g = rng()
    gam, lam = 0.5, 2.0
    tau = gam * lam
    v = g.uniform(-3, 3, 10_000)
    p = soft(v, tau)

    # condição de otimalidade do prox: (v − p)/γ ∈ λ ∂|p|
    nz = p != 0
    checar("p ≠ 0:  v − p = γλ·sign(p)", np.max(np.abs(v[nz] - p[nz] - tau * np.sign(p[nz]))), 1e-15)
    checar("p = 0  ⇔  |v| ≤ γλ", float(np.any((p == 0) != (np.abs(v) <= tau))), 0.5)

    # força bruta unidimensional em uma grade fina
    grade = np.linspace(-4, 4, 80_001)                    # passo 1e-4
    vs = v[:200]
    obj = lam * np.abs(grade)[None, :] + (grade[None, :] - vs[:, None]) ** 2 / (2 * gam)
    p_bruta = grade[np.argmin(obj, axis=1)]
    checar("soft vs. argmin por força bruta (grade 1e-4)", np.max(np.abs(p_bruta - p[:200])), 1e-4 + 1e-12)

    # separabilidade: o vetor soft(v) vence perturbações aleatórias do problema em R^10
    v10 = g.uniform(-3, 3, 10)
    p10 = soft(v10, tau)
    fobj = lambda w: lam * np.sum(np.abs(w)) + np.sum((w - v10) ** 2) / (2 * gam)
    pert = p10 + 0.1 * g.standard_normal((10_000, 10))
    folga = np.min([fobj(w) for w in pert]) - fobj(p10)
    checar("prox em R^10 vence 10^4 perturbações (−folga)", max(0.0, -folga), 1e-15)
    print(f"  fração de zeros exatos em soft(v) com v ~ U(−3, 3): {np.mean(p == 0):.4f} "
          f"(esperado γλ/3 = {tau / 3:.4f})")

    # contraste: prox da ℓ2² é v/(1 + 2γλ), que nunca zera
    p_l2 = v / (1 + 2 * gam * lam)
    print(f"  zeros exatos no prox de λ‖·‖²: {np.sum(p_l2 == 0)} de {v.size}")


# ---------------------------------------------------------------------------
# Partes 3 e 4 — ISTA, FISTA e recuperação do suporte
# ---------------------------------------------------------------------------
def figura(gaps, cota, lams, caminho):
    """gaps: dict rótulo → (gap por iteração, estilo); cota: cota do FISTA no caso mal condicionado."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for rotulo, (gap, cor, ls) in gaps.items():
        t = np.arange(1, len(gap))
        ax[0].loglog(t, np.maximum(gap[1:], 1e-16), color=cor, ls=ls, label=rotulo)
    t = np.arange(1, len(cota))
    ax[0].loglog(t, cota[1:], color="0.5", ls=":", lw=1, label=r"$2L_fR^2/(t+1)^2$ ($\kappa\approx755$)")
    ax[0].set_xlabel("iteração $t$")
    ax[0].set_ylabel(r"$F(\mathbf{w}_t) - F^\ast$")
    ax[0].set_ylim(1e-12, 1e4)
    ax[0].legend(fontsize=7.5)
    ax[0].set_title(r"(a) ISTA $\times$ FISTA ($\lambda = %g$)" % LAMBDA)

    for j in range(D):
        if W_TRUE[j] != 0:
            ax[1].plot(lams, caminho[:, j], color=f"C{j}", lw=1.4, label=f"$w_{j + 1}$")
        else:
            ax[1].plot(lams, caminho[:, j], color="0.6", lw=0.9, ls="--")
    ax[1].plot([], [], color="0.6", lw=0.9, ls="--", label=r"$w_4,\dots,w_{10}$")
    ax[1].axvline(LAMBDA, color="k", lw=0.8, ls=":")
    ax[1].set_xscale("log")
    ax[1].invert_xaxis()
    ax[1].set_xlabel(r"$\lambda$ (escala log, decrescente)")
    ax[1].set_ylabel(r"$w_j^\ast(\lambda)$")
    ax[1].legend(fontsize=7.5, loc="center right")
    ax[1].set_title("(b) Caminho de regularização")
    fig.tight_layout()
    return fig


def parte_34():
    titulo("Bônus · Partes 3 e 4 — ISTA, FISTA e recuperação do suporte")
    X, y = gerar_dados()
    autoval = np.linalg.eigvalsh(X.T @ X)
    L, mu = autoval[-1], autoval[0]
    print(f"  N = {N}, d = {D}, σ = {SIGMA}, λ = {LAMBDA}, semente fixa (comum.SEMENTE)")
    print(f"  L_f = λmax(XᵀX) = {L:.4f}  ·  λmin(XᵀX) = {mu:.4f}  ·  κ = {L / mu:.3f}")

    w_star = otimo(X, y, LAMBDA)
    F_star = objetivo(X, y, w_star, LAMBDA)
    grad = X.T @ (X @ w_star - y)
    sup = w_star != 0

    # otimalidade: 0 ∈ ∇f(w*) + λ ∂‖w*‖₁
    checar("KKT no suporte: |∇f_i + λ sign(w_i)|", np.max(np.abs(grad[sup] + LAMBDA * np.sign(w_star[sup]))), 1e-10)
    checar("KKT fora do suporte: max(|∇f_i| − λ, 0)", max(0.0, np.max(np.abs(grad[~sup])) - LAMBDA), 1e-12)
    checar("ponto fixo: ‖w* − S_{λ/L}(w* − ∇f/L)‖∞",
           np.max(np.abs(w_star - soft(w_star - grad / L, LAMBDA / L))), 1e-12)

    # recuperação do suporte
    print(f"  w*      = {np.round(w_star, 4)}")
    print(f"  w_true  = {W_TRUE}")
    suporte_ok = np.array_equal(sup, W_TRUE != 0)
    checar("suporte de w* = {1, 2, 3} (0 = sim)", float(not suporte_ok), 0.5)
    checar("sinais no suporte iguais aos de w_true (0 = sim)",
           float(np.any(np.sign(w_star[sup]) != np.sign(W_TRUE[sup]))), 0.5)
    print(f"  zeros exatos (== 0.0): {np.sum(w_star == 0)} de {D}")

    w_ols = np.linalg.solve(X.T @ X, X.T @ y)
    print(f"  OLS     = {np.round(w_ols, 4)}  (zeros exatos: {np.sum(w_ols == 0)})")
    lam_r = LAMBDA
    w_ridge = np.linalg.solve(X.T @ X + lam_r * np.eye(D), X.T @ y)
    print(f"  Ridge(λ={lam_r:g}) = {np.round(w_ridge, 4)}  (zeros exatos: {np.sum(w_ridge == 0)})")
    # encolhimento do Lasso no suporte: w_S = OLS_S − λ (X_Sᵀ X_S)⁻¹ sign(w_S)
    XS = X[:, sup]
    w_S = np.linalg.solve(XS.T @ XS, XS.T @ y - LAMBDA * np.sign(w_star[sup]))
    checar("forma fechada no suporte: (X_SᵀX_S)⁻¹(X_Sᵀy − λ s)", np.max(np.abs(w_S - w_star[sup])), 1e-10)
    erro_l = np.linalg.norm(w_star - W_TRUE)
    erro_ols = np.linalg.norm(w_ols - W_TRUE)
    print(f"  ‖w* − w_true‖ = {erro_l:.4f}  ·  ‖OLS − w_true‖ = {erro_ols:.4f}")

    # ISTA × FISTA
    Wi = ista(X, y, LAMBDA, T_ITERS)
    Wf = fista(X, y, LAMBDA, T_ITERS)
    Fi = np.array([objetivo(X, y, w, LAMBDA) for w in Wi])
    Ff = np.array([objetivo(X, y, w, LAMBDA) for w in Wf])
    gap_i, gap_f = Fi - F_star, Ff - F_star
    R2 = np.sum(w_star**2)                                  # w0 = 0
    t = np.arange(T_ITERS + 1)
    cota_i = np.r_[np.inf, L * R2 / (2 * t[1:])]
    cota_f = 2 * L * R2 / (t + 1) ** 2
    checar("ISTA monótono: max(F_{t+1} − F_t, 0)", max(0.0, np.max(np.diff(Fi))), 1e-12)
    checar("ISTA: max(gap − L R²/(2t), 0)", max(0.0, np.max(gap_i[1:] - cota_i[1:])), 1e-12)
    checar("FISTA: max(gap − 2L R²/(t+1)², 0)", max(0.0, np.max(gap_f[1:] - cota_f[1:])), 1e-12)

    def primeira(gap, tol):
        """Primeira iteração a partir da qual o gap fica abaixo de tol para sempre."""
        acima = np.nonzero(gap >= tol)[0]
        k = 0 if acima.size == 0 else int(acima[-1]) + 1
        return k if k < len(gap) else None

    for tol in (1e-4, 1e-8, 1e-12):
        print(f"  iterações até F − F* < {tol:.0e}:  ISTA {primeira(gap_i, tol)}  ·  FISTA {primeira(gap_f, tol)}")
    taxa = 1 - mu / L
    print(f"  taxa linear teórica do ISTA (fortemente convexo): 1 − μ/L = {taxa:.4f}")

    # contraste: colunas fortemente correlacionadas (Toeplitz 0,95^|i−j|) → κ grande
    idx = np.arange(D)
    C = np.linalg.cholesky(0.95 ** np.abs(idx[:, None] - idx[None, :]))
    Xc = X @ C.T
    yc = Xc @ W_TRUE + (y - X @ W_TRUE)                    # mesmo ruído
    av = np.linalg.eigvalsh(Xc.T @ Xc)
    Fc_star = objetivo(Xc, yc, otimo(Xc, yc, LAMBDA, 50000), LAMBDA)
    it = 5000
    gi = np.array([objetivo(Xc, yc, w, LAMBDA) for w in ista(Xc, yc, LAMBDA, it)]) - Fc_star
    gf = np.array([objetivo(Xc, yc, w, LAMBDA) for w in fista(Xc, yc, LAMBDA, it)]) - Fc_star
    print(f"  correlacionado: κ = {av[-1] / av[0]:.1f}")
    for tol in (1e-2, 1e-4, 1e-8):
        print(f"    iterações até F − F* < {tol:.0e}:  ISTA {primeira(gi, tol)}  ·  FISTA {primeira(gf, tol)}")
    t_sup_i = next(k for k in range(T_ITERS + 1) if np.array_equal(Wi[k] != 0, sup) and
                   all(np.array_equal(Wi[j] != 0, sup) for j in range(k, T_ITERS + 1)))
    print(f"  ISTA identifica o suporte definitivo a partir da iteração {t_sup_i}")

    # caminho de regularização e λ_max
    lam_max = np.max(np.abs(X.T @ y))
    checar("λ ≥ λ_max = ‖Xᵀy‖∞  ⇒  w* = 0", np.max(np.abs(otimo(X, y, 1.0001 * lam_max, 3000))), 1e-15)
    lams = np.geomspace(lam_max, 0.01 * lam_max, 60)
    caminho = np.array([otimo(X, y, lam, 3000) for lam in lams])
    print(f"  λ_max = {lam_max:.3f}")
    faixa = [lam for lam, w in zip(lams, caminho) if np.array_equal(w != 0, W_TRUE != 0)]
    if faixa:
        print(f"  suporte exato para λ ∈ [{min(faixa):.2f}, {max(faixa):.2f}] na grade")

    # robustez: recuperação do suporte em 100 sementes
    acertos = 0
    for s in range(100):
        Xs, ys = gerar_dados(1000 + s)
        acertos += np.array_equal(otimo(Xs, ys, LAMBDA, 3000) != 0, W_TRUE != 0)
    print(f"  suporte exato em {acertos}/100 sementes (1000–1099) com λ = {LAMBDA}")

    Rc2 = np.sum(otimo(Xc, yc, LAMBDA, 50000) ** 2)
    cota_c = 2 * av[-1] * Rc2 / (np.arange(it + 1) + 1) ** 2
    checar("FISTA (correlacionado): max(gap − 2L R²/(t+1)², 0)", max(0.0, np.max(gf[1:] - cota_c[1:])), 1e-10)
    gaps = {r"ISTA ($\kappa\approx8$)": (gap_i, "C0", "-"), r"FISTA ($\kappa\approx8$)": (gap_f, "C1", "-"),
            r"ISTA ($\kappa\approx755$)": (gi, "C0", "--"), r"FISTA ($\kappa\approx755$)": (gf, "C1", "--")}
    fig = figura(gaps, cota_c, lams, caminho)
    print(f"  figura: {salvar_figura(fig, 'bonus_ista').name}")
    plt.close(fig)


def main():
    parte_1()
    parte_2()
    parte_34()


if __name__ == "__main__":
    main()
