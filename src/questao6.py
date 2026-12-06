"""Questão 6 — Otimização estocástica, momento e métodos adaptativos.

Roda sozinho:  uv run python src/questao6.py

Partes: A (mini-batch), B (Robbins–Monro), C/D (momento, RMSProp, Adam: teoria
no relatório, conferências aqui) e E (SGD no dataset D, quadrática mal
condicionada e Newton).
"""

from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np

from comum import SEMENTE, checar, rng, salvar_figura, titulo
from dados import y_prices
from questao2 import W_EXATO
from questao5 import R_EXATO, XZ, T_mat

N = XZ.shape[0]
y = y_prices

# ---------------------------------------------------------------------------
# Perda empírica: L(w) = (1/N) Σ ℓ_i(w), ℓ_i(w) = (x_iᵀw − y_i)², dados padronizados
# ---------------------------------------------------------------------------
W_PAD = np.linalg.solve(XZ.T @ XZ, XZ.T @ y)          # solução das equações normais


def perda(w):
    return np.mean((XZ @ w - y) ** 2)


def grads_individuais(w):
    """Matriz (N, d) com ∇ℓ_i(w) = 2(x_iᵀw − y_i) x_i em cada linha."""
    return 2 * (XZ @ w - y)[:, None] * XZ


def grad_lote(w, idx):
    return grads_individuais(w)[idx].mean(axis=0)


# hiperparâmetros do SGD (não fixados pelo enunciado; justificados no relatório)
ALPHA0 = 0.1
GAMMA = 0.02
EPOCAS = 200
LOTES = (1, 2, 6)
N_SEMENTES = 20


def sgd(B, semente, w0=None):
    """SGD com α_t = α0/(1 + γt), t = nº de atualizações; cada época percorre uma
    permutação aleatória das N amostras em lotes de tamanho B (sem reposição)."""
    gen = rng(semente)
    w = np.zeros(XZ.shape[1]) if w0 is None else w0.copy()
    traj, t = [w.copy()], 0
    for _ in range(EPOCAS):
        perm = gen.permutation(N)
        for ini in range(0, N, B):
            alpha = ALPHA0 / (1 + GAMMA * t)
            w = w - alpha * grad_lote(w, perm[ini:ini + B])
            t += 1
        traj.append(w.copy())                         # um ponto por época
    return np.array(traj), t


# ---------------------------------------------------------------------------
# Quadrática f(w) = ½(100 w1² + w2²), w0 = (10, 10)
# ---------------------------------------------------------------------------
LAM = np.array([100.0, 1.0])
W0_Q = np.array([10.0, 10.0])
TOL_Q = 1e-6
MAX_IT = 200_000


def grad_q(w):
    return LAM * w


def f_q(w):
    return 0.5 * np.sum(LAM * w**2)


def rodar(passo, w0=W0_Q):
    """Itera w ← passo(w, estado, t) até ‖w‖ < 1e-6; devolve trajetória e nº de its."""
    w, estado, traj = w0.copy(), {}, [w0.copy()]
    for t in range(1, MAX_IT + 1):
        w = passo(w, estado, t)
        traj.append(w.copy())
        if np.linalg.norm(w) < TOL_Q:
            return np.array(traj), t
    return np.array(traj), None


def passo_gd(alpha):
    return lambda w, s, t: w - alpha * grad_q(w)


def passo_polyak(alpha, beta):
    def p(w, s, t):
        s["v"] = beta * s.get("v", 0 * w) + alpha * grad_q(w)
        return w - s["v"]
    return p


def passo_nag(alpha, beta):
    def p(w, s, t):
        v = s.get("v", 0 * w)
        s["v"] = beta * v + alpha * grad_q(w - beta * v)
        return w - s["v"]
    return p


def passo_adam(alpha, b1, b2, eps):
    def p(w, s, t):
        g = grad_q(w)
        s["m"] = b1 * s.get("m", 0 * w) + (1 - b1) * g
        s["v"] = b2 * s.get("v", 0 * w) + (1 - b2) * g * g
        m_hat = s["m"] / (1 - b1**t)
        v_hat = s["v"] / (1 - b2**t)
        return w - alpha * m_hat / (np.sqrt(v_hat) + eps)
    return p


def passo_newton(w, s, t):
    H = np.diag(LAM)
    return w - np.linalg.solve(H, grad_q(w))


def raio_momento(alpha, beta, lam, nesterov=False):
    """Maior |raiz| do polinômio característico do modo λ (Polyak ou NAG)."""
    a = 1 - alpha * lam
    coef = [1, -(a * (1 + beta)), a * beta] if nesterov else [1, -(1 + beta - alpha * lam), beta]
    return np.max(np.abs(np.roots(coef)))


# ---------------------------------------------------------------------------
def parte_a() -> None:
    print("\nParte A — estimador de mini-batch (enumeração exata)")
    w = rng().normal(size=3)
    G = grads_individuais(w)
    gL = G.mean(axis=0)
    sigma2 = np.mean(np.sum((G - gL) ** 2, axis=1))       # E‖∇ℓ_i − ∇L‖²
    print(f"  em w aleatório: σ² = (1/N)Σ‖∇ℓ_i − ∇L‖² = {sigma2:.6f}")
    checar("∇L = (1/N)Σ∇ℓ_i = (2/N)Xᵀ(Xw − y)", np.max(np.abs(gL - 2 * XZ.T @ (XZ @ w - y) / N)), 1e-14)
    for B in (1, 2, 3):
        tuplas = np.array(list(product(range(N), repeat=B)))      # N^B lotes equiprováveis
        gB = G[tuplas].mean(axis=1)
        checar(f"A.1: B = {B}, com reposição: E[g_B] = ∇L ({N**B} lotes)",
               np.max(np.abs(gB.mean(axis=0) - gL)), 1e-14)
        var = np.mean(np.sum((gB - gL) ** 2, axis=1))
        checar(f"A.2: B = {B}, com reposição: Var(g_B) = σ²/B", abs(var - sigma2 / B) / sigma2, 1e-13)
    for B in (1, 2, 3, 6):
        sub = np.array(list(combinations(range(N), B)))
        gB = G[sub].mean(axis=1)
        var = np.mean(np.sum((gB - gL) ** 2, axis=1))
        fator = (N - B) / (N - 1)
        checar(f"sem reposição, B = {B}: E = ∇L e Var = (σ²/B)(N−B)/(N−1)",
               max(np.max(np.abs(gB.mean(axis=0) - gL)), abs(var - sigma2 / B * fator) / sigma2), 1e-13)


def parte_b() -> None:
    print("\nParte B — Robbins–Monro e ruído com passo constante")
    # f = (λ/2)w², gradiente com ruído N(0, σ²): variância estacionária α σ² / (λ(2 − αλ))
    lam, sig, alpha = 1.0, 1.0, 0.05
    gen = rng()
    n_cad, T = 2000, 3000
    w = np.full(n_cad, 5.0)
    for _ in range(T):
        w = w - alpha * (lam * w + sig * gen.normal(size=n_cad))
    teo = alpha * sig**2 / (lam * (2 - alpha * lam))
    print(f"  passo constante α = {alpha}: Var(w_∞) empírica = {w.var():.5f} · teórica = {teo:.5f}")
    checar("variância estacionária com α constante (relativo, 2000 cadeias)", abs(w.var() - teo) / teo, 0.1)
    # α_t = 1/(λ(t+1)): Robbins–Monro → w_t = média dos ruídos → Var ~ σ²/t
    w = np.full(n_cad, 5.0)
    for t in range(T):
        w = w - 1 / (lam * (t + 1)) * (lam * w + sig * gen.normal(size=n_cad))
    print(f"  α_t = 1/(t+1): Var(w_T) = {w.var():.2e} (≈ σ²/T = {sig**2 / T:.2e})")
    checar("Robbins–Monro: Var(w_T) ≈ σ²/T (relativo)", abs(w.var() - sig**2 / T) * T, 0.1)
    # B.3: Σ α0/t^γ e Σ α0²/t^{2γ} (somas parciais crescem ou estabilizam)
    t = np.arange(1, 10**7 + 1, dtype=float)
    for gam in (0.4, 0.5, 0.75, 1.0, 1.2):
        s1 = np.sum(t ** -gam)
        s2_a, s2_b = np.sum(t[:10**6] ** (-2 * gam)), np.sum(t ** (-2 * gam))
        print(f"  γ = {gam:4}: Σ_{{t≤1e7}} t^-γ = {s1:12.2f} · Σ t^-2γ (1e6 → 1e7): {s2_a:.4f} → {s2_b:.4f}")


def parte_cd() -> None:
    print("\nPartes C e D — conferências algébricas")
    # C.2: média exponencial de gradientes alternados vs constantes
    beta, alpha, T = 0.9, 1.0, 200
    v_alt = v_cte = 0.0
    for s in range(T):
        v_alt = beta * v_alt + alpha * (-1) ** s
        v_cte = beta * v_cte + alpha
    checar("C.2: |v| alternado → α/(1+β)", abs(abs(v_alt) - alpha / (1 + beta)), 1e-9)
    checar("C.2: v constante → α/(1−β)", abs(v_cte - alpha / (1 - beta)), 1e-8)
    # D.2: m_t = (1−β1) Σ β1^{t−i} g_i e E[m_t] = (1 − β1^t) E[g]
    gen = rng()
    b1, T = 0.9, 50
    g = gen.normal(loc=3.0, size=(T, 4))
    m = np.zeros(4)
    for t in range(1, T + 1):
        m = b1 * m + (1 - b1) * g[t - 1]
        expl = (1 - b1) * np.sum(b1 ** (t - np.arange(1, t + 1))[:, None] * g[:t], axis=0)
        assert np.max(np.abs(m - expl)) < 1e-13
    checar("D.2: m_t = (1−β1) Σ β1^{t−i} g_i (t = 1..50)", np.max(np.abs(m - expl)), 1e-13)
    pesos = (1 - b1) * b1 ** (T - np.arange(1, T + 1))
    checar("D.2: Σ pesos = 1 − β1^t", abs(pesos.sum() - (1 - b1**T)), 1e-15)
    # viés em t pequeno, com g_i ~ média 3 (Monte Carlo)
    Gs = gen.normal(loc=3.0, size=(200_000, 5))
    m = np.zeros(Gs.shape[0])
    for t in range(1, 6):
        m = b1 * m + (1 - b1) * Gs[:, t - 1]
    print(f"  t = 5: E[m_5] ≈ {m.mean():.4f} · (1 − β1^5)·3 = {(1 - b1**5) * 3:.4f}"
          f" · E[m̂_5] ≈ {m.mean() / (1 - b1**5):.4f}")
    checar("D.2: m̂_t = m_t/(1 − β1^t) não viesado (Monte Carlo, t = 5)",
           abs(m.mean() / (1 - b1**5) - 3.0), 2e-2)
    # D.1: RMSProp/Adam são invariantes a reescala de coordenadas (ε → 0)
    def precond_rmsprop(gs, b2=0.999, eps=0.0):
        """Passos −g_t/(√v_t + ε) do RMSProp para uma sequência de gradientes."""
        v, passos = np.zeros(gs.shape[1]), []
        for g in gs:
            v = b2 * v + (1 - b2) * g * g
            passos.append(-g / (np.sqrt(v) + eps))
        return np.array(passos)

    gs = gen.normal(size=(30, 2))
    escala = np.array([1000.0, 0.001])                  # coordenadas com escalas muito diferentes
    checar("D.1: passo do RMSProp invariante a reescala diagonal do gradiente (ε = 0)",
           np.max(np.abs(precond_rmsprop(gs) - precond_rmsprop(gs * escala))), 1e-12)
    m1 = (1 - b1) * gs[0] / (1 - b1)
    v1 = (1 - 0.999) * gs[0] ** 2 / (1 - 0.999)
    checar("D.2: 1º passo do Adam = α·sign(g_1) (ε = 0)",
           np.max(np.abs(m1 / np.sqrt(v1) - np.sign(gs[0]))), 1e-15)


def parte_e1() -> dict:
    print("\nParte E.1 — SGD no dataset D padronizado (α_t = α0/(1+γt), 200 épocas)")
    checar("equações normais padronizadas mapeadas: T ŵ_pad = ŵ (Q2)",
           np.max(np.abs(T_mat() @ W_PAD - W_EXATO)), 1e-12)
    H = 2 * XZ.T @ XZ / N
    print(f"  Hessiana de L: autovalores {np.linalg.eigvalsh(H)} (= 2(1−r), 2, 2(1+r))")
    checar("autovalores de ∇²L = 2(1 ∓ r), 2", np.max(np.abs(np.linalg.eigvalsh(H)
           - 2 * np.array([1 - R_EXATO, 1, 1 + R_EXATO]))), 1e-14)
    Lmax_i = np.max(2 * np.sum(XZ**2, axis=1))
    print(f"  ŵ_pad = {W_PAD} · L* = {perda(W_PAD):.6f}")
    G = grads_individuais(W_PAD)
    print(f"  ruído no ótimo: σ²(ŵ) = (1/N)Σ‖∇ℓ_i(ŵ)‖² = {np.mean(np.sum(G**2, axis=1)):.6f}"
          f" (∇L(ŵ) = {np.max(np.abs(G.mean(axis=0))):.1e})")
    print(f"  maior curvatura individual 2‖x_i‖² = {Lmax_i:.4f} → 2/L_i = {2 / Lmax_i:.4f} > α0 = {ALPHA0}")
    res = {}
    for B in LOTES:
        erros, finais, n_upd = [], [], None
        for k in range(N_SEMENTES):
            traj, n_upd = sgd(B, SEMENTE + k)
            erros.append(np.linalg.norm(traj - W_PAD, axis=1))
            finais.append(traj[-1])
        erros = np.array(erros)
        finais = np.array(finais)
        res[B] = dict(erros=erros, traj=sgd(B, SEMENTE)[0], n_upd=n_upd)
        med = np.median(erros[:, -1])
        print(f"  B = {B}: {n_upd} atualizações · ‖w_200 − ŵ‖: mediana {med:.2e},"
              f" máx {erros[:, -1].max():.2e} · desvio entre sementes das últimas 50 épocas"
              f" (mediana) {np.median(np.std(erros[:, -50:], axis=1)):.2e}")
        print(f"         L(w_200) − L* (mediana) = {np.median([perda(w) - perda(W_PAD) for w in finais]):.2e}")
        res[B]["med_final"] = med
        print(f"         w_200 (semente {SEMENTE}) = {res[B]['traj'][-1]}")
    checar("B = 6 é determinístico (todas as sementes iguais)",
           np.max(np.abs(res[6]["erros"] - res[6]["erros"][0])), 1e-15)
    checar("B = 6: ‖w_200 − ŵ‖ (GD com passo decrescente)", res[6]["med_final"], 1e-6)
    checar("B = 1: ‖w_200 − ŵ‖ (mediana de 20 sementes)", res[1]["med_final"], 1e-2)
    return res


def parte_e2() -> dict:
    print("\nParte E.2/E.3 — quadrática ½(100w1² + w2²), w0 = (10, 10), parada ‖w‖ < 1e-6")
    a_cheb = 2 / (LAM.max() + LAM.min())
    metodos = {
        "GD (α* = 2/101)": passo_gd(a_cheb),
        "Polyak (α = 0,01, β = 0,9)": passo_polyak(0.01, 0.9),
        "NAG (α = 0,01, β = 0,9)": passo_nag(0.01, 0.9),
        "Adam (α = 0,1)": passo_adam(0.1, 0.9, 0.999, 1e-8),
        "Newton": passo_newton,
    }
    res = {}
    for nome, p in metodos.items():
        traj, its = rodar(p)
        res[nome] = (traj, its)
        print(f"  {nome:28s}: {its} iterações · ‖w_final‖ = {np.linalg.norm(traj[-1]):.3e}")
    # GD com α*: ‖w_k‖ = (99/101)^k ‖w0‖ exatamente → k = ⌈ln(‖w0‖/tol)/ln(101/99)⌉
    k_teo = int(np.ceil(np.log(np.linalg.norm(W0_Q) / TOL_Q) / np.log(101 / 99)))
    traj = res["GD (α* = 2/101)"][0]
    razoes = np.linalg.norm(traj[1:], axis=1) / np.linalg.norm(traj[:-1], axis=1)
    checar("GD: ‖w_{k+1}‖/‖w_k‖ = 99/101 em todo passo", np.max(np.abs(razoes - 99 / 101)), 1e-13)
    checar("GD: nº de iterações = ⌈ln(10√2/1e-6)/ln(101/99)⌉ = %d" % k_teo,
           abs(res["GD (α* = 2/101)"][1] - k_teo), 0.5)
    for nome, nest in (("Polyak", False), ("NAG", True)):
        r100, r1 = raio_momento(0.01, 0.9, 100, nest), raio_momento(0.01, 0.9, 1, nest)
        print(f"  {nome}: raio espectral do modo λ=100: {r100:.6f} · modo λ=1: {r1:.6f}")
    checar("Polyak: |raízes| = √β = √0,9 nos dois modos",
           max(abs(raio_momento(0.01, 0.9, 100) - np.sqrt(0.9)), abs(raio_momento(0.01, 0.9, 1) - np.sqrt(0.9))), 1e-12)
    checar("NAG: modo λ=100 tem raízes nulas (αλ = 1)", raio_momento(0.01, 0.9, 100, True), 1e-12)
    checar("NAG: modo λ=1 tem |raiz| = √(0,99·0,9)", abs(raio_momento(0.01, 0.9, 1, True) - np.sqrt(0.891)), 1e-12)
    trajN = res["NAG (α = 0,01, β = 0,9)"][0]
    checar("NAG: w1 (modo λ=100) ≡ 0 a partir de t = 1", np.max(np.abs(trajN[1:, 0])), 1e-15)
    checar("Newton: w_1 = 0 exatamente (1 iteração)", np.max(np.abs(res["Newton"][0][1])), 1e-15)
    # oscilação: nº de trocas de sinal estritas (w_t,j · w_{t+1},j < 0) em cada coordenada
    for nome, (traj, its) in res.items():
        trocas = [int(np.sum(traj[:-1, j] * traj[1:, j] < 0)) for j in (0, 1)]
        print(f"  trocas de sinal (w1, w2) — {nome}: {trocas}")
    return res


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def figura_sgd(res):
    cores = {1: "tab:red", 2: "tab:orange", 6: "tab:blue"}
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axs[0]
    ep = np.arange(EPOCAS + 1)
    for B in LOTES:
        e = res[B]["erros"]
        ax.semilogy(ep, np.median(e, axis=0), color=cores[B], label=f"$B = {B}$ (mediana)")
        ax.fill_between(ep, e.min(axis=0), e.max(axis=0), color=cores[B], alpha=0.2)
    ax.set_xlabel("época")
    ax.set_ylabel(r"$\|\mathbf{w} - \hat{\mathbf{w}}\|_2$")
    ax.set_title(f"(a) SGD, {N_SEMENTES} sementes (faixa = mín.–máx.)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax = axs[1]
    for B in LOTES:
        tr = res[B]["traj"]
        ax.plot(tr[:, 1], tr[:, 2], ".-", ms=2, lw=0.7, color=cores[B], label=f"$B = {B}$")
    ax.plot(W_PAD[1], W_PAD[2], "k*", ms=12, label=r"$\hat{\mathbf{w}}$ (eq. normais)")
    ax.set_xlabel(r"$\tilde w_1$ (área padronizada)")
    ax.set_ylabel(r"$\tilde w_2$ (idade padronizada)")
    ax.set_title("(b) Trajetórias (uma semente, um ponto por época)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def figura_quadratica(res):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axs[0]
    g1, g2 = np.meshgrid(np.linspace(-11, 11, 400), np.linspace(-11, 11, 400))
    ax.contour(g1, g2, 0.5 * (100 * g1**2 + g2**2), levels=np.geomspace(0.5, 6000, 14),
               colors="gray", linewidths=0.6)
    cores = ["tab:blue", "tab:orange", "tab:green", "tab:red", "k"]
    for (nome, (traj, its)), cor in zip(res.items(), cores):
        n = min(len(traj), 120)
        ax.plot(traj[:n, 0], traj[:n, 1], ".-", ms=2.5, lw=0.8, color=cor, label=nome)
    ax.set_xlim(-11, 11)
    ax.set_ylim(-1, 11)
    ax.set_xlabel("$w_1$ (curvatura 100)")
    ax.set_ylabel("$w_2$ (curvatura 1)")
    ax.set_title("(a) Primeiras 120 iterações")
    ax.legend(fontsize=8, loc="upper left")
    ax = axs[1]
    for (nome, (traj, its)), cor in zip(res.items(), cores):
        nrm = np.maximum(np.linalg.norm(traj, axis=1), 1e-17)
        ax.semilogy(nrm, color=cor, lw=1, label=f"{nome}: {its} it" + ("s" if its > 1 else ""))
    ax.axhline(TOL_Q, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("iteração $t$")
    ax.set_ylabel(r"$\|\mathbf{w}_t\|_2$")
    ax.set_title(r"(b) Distância ao ótimo (parada em $10^{-6}$)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig


def main() -> None:
    titulo("Questão 6 — Estocástico, momento e métodos adaptativos")
    parte_a()
    parte_b()
    parte_cd()
    r1 = parte_e1()
    r2 = parte_e2()
    fig = figura_sgd(r1)
    print(f"  figura: {salvar_figura(fig, 'q6_sgd').name}")
    plt.close(fig)
    fig = figura_quadratica(r2)
    print(f"  figura: {salvar_figura(fig, 'q6_quadratica').name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
