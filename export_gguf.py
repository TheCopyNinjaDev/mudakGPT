from pathlib import Path

from mudakgpt.checkpoints.gguf import export


if __name__ == "__main__":
    export(Path(__file__).resolve().parent)
