"""Utilidades compartilhadas: semente, pasta de figuras e checagens numéricas."""

from pathlib import Path

import numpy as np

SEMENTE = 42
RAIZ = Path(__file__).resolve().parent.parent
FIGURAS = RAIZ / "relatorio" / "figuras"


def rng(semente: int = SEMENTE) -> np.random.Generator:
    """Gerador com semente fixa (use sempre este nos experimentos)."""
    return np.random.default_rng(semente)


def salvar_figura(fig, nome: str) -> Path:
    """Salva a figura em relatorio/figuras/<nome>.pdf."""
    FIGURAS.mkdir(parents=True, exist_ok=True)
    caminho = FIGURAS / f"{nome}.pdf"
    fig.savefig(caminho, bbox_inches="tight")
    return caminho


def checar(descricao: str, valor: float, tol: float) -> None:
    """Imprime e verifica que valor < tol (falha alto se não)."""
    ok = valor < tol
    print(f"  [{'OK' if ok else 'FALHOU'}] {descricao}: {valor:.3e} (tol {tol:.0e})")
    assert ok, descricao


def titulo(texto: str) -> None:
    print(f"\n{'=' * 60}\n{texto}\n{'=' * 60}")
