from pathlib import Path

from mudakgpt.checkpoints import load_model
from mudakgpt.data import Tokenizer
from mudakgpt.inference import generate


def main():
    folder = Path(__file__).resolve().parent
    tokenizer = Tokenizer.load(folder / "tokenizer.json")
    model = load_model(folder / "mudakV1.npz", tokenizer.vocab_size)
    tokens = tokenizer.encode("Привет")
    generated = generate(model, tokens, max_new_tokens=100, eos_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(generated))


if __name__ == "__main__":
    main()
