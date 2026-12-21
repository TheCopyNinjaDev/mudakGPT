import numpy as np

from ..models.gpt import Mudak
from ..nn.functional import softmax


def generate(model: Mudak, tokens: np.ndarray, max_new_tokens: int, eos_token_id: int) -> np.ndarray:
    for _ in range(max_new_tokens):
        context = tokens[-model.config.max_seq_len:]

        logits = model.forward(context)
        probabilities = softmax(logits[-1])

        random_token = np.random.choice(model.config.vocab_size, p=probabilities)

        if random_token == eos_token_id:
            break

        tokens = np.append(tokens, random_token)

    return tokens
