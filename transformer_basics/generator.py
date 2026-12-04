import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .layers import EncoderLayer, FeedForward, MultiheadAttention


class GeneratorTransformer(torch.nn.Module):
    def __init__(self, tokenizer, max_length=128, d_model=64, num_heads=4,
                 num_layers=2, d_ff=128, dropout=0.1):
        super().__init__()
        self.tokenizer = tokenizer
        self.bos_token_id = tokenizer.token_to_id("<s>")
        self.eos_token_id = tokenizer.token_to_id("</s>")
        if self.bos_token_id is None or self.eos_token_id is None:
            raise ValueError("Токенизатор должен содержать токены <s> и </s>.")
        self.max_length = max_length
        self.config = dict(max_length=max_length, d_model=d_model, num_heads=num_heads,
                           num_layers=num_layers, d_ff=d_ff, dropout=dropout)
        vocab_size = tokenizer.get_vocab_size()
        self.embedding = torch.nn.Embedding(vocab_size, d_model)
        self.positions = torch.nn.Embedding(max_length, d_model)
        self.blocks = torch.nn.ModuleList([
            EncoderLayer(MultiheadAttention(d_model, num_heads, dropout),
                         FeedForward(d_model, d_ff, dropout), dropout)
            for _ in range(num_layers)
        ])
        self.normalize = torch.nn.LayerNorm(d_model)
        self.projection = torch.nn.Linear(d_model, vocab_size)
        causal_mask = torch.ones(max_length, max_length, dtype=torch.bool).tril()
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, token_ids):
        length = token_ids.size(1)
        if not 1 <= length <= self.max_length:
            raise ValueError("Длина входа выходит за пределы контекста модели.")
        positions = torch.arange(length, device=token_ids.device)
        hidden = self.embedding(token_ids) + self.positions(positions)
        mask = self.causal_mask[None, :length, :length]
        for block in self.blocks:
            hidden = block(hidden, mask)
        return self.projection(self.normalize(hidden))

    @torch.inference_mode()
    def generate(self, prompt, context_len=50, temperature=1.0, max_out_tokens=200):
        if context_len < 1 or max_out_tokens < 0:
            raise ValueError("Длина контекста должна быть положительной, а лимит генерации — неотрицательным.")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Температура должна быть положительной и конечной.")
        self.eval()
        context_len = min(context_len, self.max_length)
        device = self.embedding.weight.device
        generated = [self.bos_token_id] + self.tokenizer.encode(
            prompt, add_special_tokens=False
        ).ids

        for _ in range(max_out_tokens):
            token_ids = torch.tensor([generated[-context_len:]], device=device)
            logits = self(token_ids)[0, -1].float()
            logits[self.bos_token_id] = -torch.inf
            probabilities = ((logits - logits.max()) / temperature).softmax(dim=-1)
            next_token = torch.multinomial(probabilities, 1).item()
            generated.append(next_token)
            if next_token == self.eos_token_id:
                break

        return self.tokenizer.decode(generated)

    @classmethod
    def load_from_checkpoint(cls, path, device="cpu"):
        path = Path(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        tokenizer = Tokenizer.from_file(str(path.with_suffix(".tokenizer.json")))
        model = cls(tokenizer, **checkpoint["config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        return model.to(device).eval()
