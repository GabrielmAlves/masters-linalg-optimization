"""Roda todas as questões em ordem: uv run python src/main.py"""

import matplotlib

matplotlib.use("Agg")  # salva figuras sem abrir janelas

import questao1
import questao2
import questao3
import questao4
import questao5
import questao6
import bonus


def main() -> None:
    for q in (questao1, questao2, questao3, questao4, questao5, questao6, bonus):
        q.main()
    print("\nTodas as questões (e o bônus) rodaram.")


if __name__ == "__main__":
    main()
