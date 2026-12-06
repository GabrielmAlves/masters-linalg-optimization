# masters-linalg-optimization

Projeto Final de **Álgebra Linear e Otimização para Machine Learning** (IC/UNICAMP, 2º semestre de 2026).

- Relatório técnico (LaTeX): `relatorio/` → PDF em `relatorio/build/main.pdf`
- Código de validação numérica (só NumPy + matplotlib): `src/`
- Notebook guia do professor: `projeto_guia_algebra_otimizacao.ipynb`

## Reproduzir

Requer [uv](https://docs.astral.sh/uv/). O Python 3.12 é fixado em `.python-version` e as versões exatas em `uv.lock`.

```bash
uv sync                          # cria .venv com as versões travadas
uv run python src/main.py        # roda as questões 1-6 e o bônus e gera as figuras
uv run python src/questao3.py    # uma questão isolada (questao1.py ... questao6.py)
uv run python src/bonus.py       # questão bônus (ISTA/FISTA)
```

As figuras são salvas em `relatorio/figuras/`. Todos os experimentos aleatórios usam semente fixa (`SEMENTE = 42` em `src/comum.py`).

Notebook guia (opcional):

```bash
uv run --group dev jupyter lab
```

## Compilar o relatório

```bash
cd relatorio
latexmk main.tex   # PDF em build/main.pdf
```
