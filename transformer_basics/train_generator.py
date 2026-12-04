import argparse
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.utils.data import DataLoader, Dataset

from .generator import GeneratorTransformer


def paragraphs(text):
    return [block for block in re.split(r"(?<=\n\n)", text) if block]


def train_tokenizer(blocks):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=1024, min_frequency=2, special_tokens=["<s>", "</s>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(blocks, trainer)
    return tokenizer


class TextWindows(Dataset):
    def __init__(self, blocks, tokenizer, max_length):
        self.max_length = max_length
        bos = tokenizer.token_to_id("<s>")
        eos = tokenizer.token_to_id("</s>")
        self.tokens = []
        for encoding in tokenizer.encode_batch(blocks, add_special_tokens=False):
            self.tokens.extend([bos, *encoding.ids, eos])
        self.starts = range(0, len(self.tokens) - 1, max_length)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        window = torch.tensor(self.tokens[start:start + self.max_length + 1])
        return window[:-1], window[1:]


def main():
    parser = argparse.ArgumentParser(description="Обучение генератора текста.")
    parser.add_argument("--text", type=Path, default=Path("training_text.txt"),
                        help="Путь к учебному тексту в UTF-8.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoint.pt"),
                        help="Путь для сохранения модели.")
    args = parser.parse_args()

    text = args.text.read_text(encoding="utf-8")
    if not text.strip():
        parser.error("Учебный текст пуст.")

    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blocks = paragraphs(text)
    tokenizer = train_tokenizer(blocks)
    model = GeneratorTransformer(tokenizer).to(device)
    dataset = TextWindows(blocks, tokenizer, model.max_length)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    epochs = 4
    print(f"Устройство: {device}. Блоков: {len(blocks)}. Токенов: {len(dataset.tokens)}. "
          f"Окон: {len(dataset)}. Целей в последнем окне: {len(dataset[-1][1])}.",
          flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * targets.numel()
        mean_loss = total_loss / (len(dataset.tokens) - 1)
        print(f"Эпоха {epoch}/{epochs}, средняя потеря на токен: {mean_loss:.4f}", flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.checkpoint.with_suffix(".tokenizer.json")))
    torch.save({"config": model.config, "model_state_dict": model.state_dict()}, args.checkpoint)
    print(f"Модель сохранена: {args.checkpoint}")


if __name__ == "__main__":
    main()
