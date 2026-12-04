import argparse
from pathlib import Path

import torch

from .generator import GeneratorTransformer


def chat():
    parser = argparse.ArgumentParser(description="Продолжение текста с обученной моделью.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoint.pt"),
                        help="Путь к сохранённой модели.")
    parser.add_argument("--seed", type=int, help="Начальное значение генератора случайных чисел.")
    args = parser.parse_args()

    torch.set_num_threads(2)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model = GeneratorTransformer.load_from_checkpoint(args.checkpoint)
    while True:
        try:
            prompt = input("Вы: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip().lower() == "quit":
            break
        response = model.generate(prompt, context_len=50, temperature=0.8, max_out_tokens=40)
        print(f"Бот: {response}")


if __name__ == "__main__":
    chat()
