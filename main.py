import argparse
from pathlib import Path

from mudakgpt.checkpoints import load_model
from mudakgpt.data import Tokenizer
from mudakgpt.devices import resolve_device
from mudakgpt.inference import generate


def main():
    parser = argparse.ArgumentParser(description="Генерация текста с mudakGPT")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Папка с mudakV1.npz и tokenizer.json")
    parser.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda", "gpu", "metal", "mps"),
                        help="Устройство для генерации (по умолчанию CPU)")
    args = parser.parse_args()
    folder = args.model_dir
    try:
        device = resolve_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    tokenizer = Tokenizer.load(folder / "tokenizer.json")
    model = load_model(folder / "mudakV1.npz", tokenizer.vocab_size, device=device)
    tokens = tokenizer.encode("Привет")
    generated = generate(model, tokens, max_new_tokens=100, eos_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(generated))


if __name__ == "__main__":
    main()
