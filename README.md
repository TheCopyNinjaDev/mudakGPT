# mudakGPT

Языковая модель на NumPy с ручным обратным распространением ошибки.
В [mudak.ipynb](mudak.ipynb) собран весь сценарий обучения. Окружение создаётся командой
`uv sync`. Ноутбук запускается из корня проекта с ядром из `.venv`.

## Архитектура модели

```text
Идентификаторы токенов
  ↓
GPTBackbone
  ├─ Сумма токенных и позиционных эмбеддингов
  ├─ TransformerBlock × num_layers
  │    x = x + MultiHeadAttention(LayerNorm(x))  с причинной маской
  │    x = x + FeedForward(LayerNorm(x))        Linear → GELU → Linear
  └─ LayerNorm
  ↓
lm_head (Linear) → логиты следующего токена для каждой позиции
```

| Пакет | За что отвечает |
| --- | --- |
| [nn](mudakgpt/nn/) | Базовый Module, слои, внимание, функции и их производные. Не зависит от GPT. |
| [models/gpt](mudakgpt/models/gpt/) | Конфигурация, блок трансформера, GPTBackbone и языковая модель Mudak. |
| [data](mudakgpt/data/) | Байтовый BPE, границы абзацев и сдвинутые на один токен пары входов и целей. |
| [training](mudakgpt/training/) | Функция потерь, AdamW, шаг обучения, цикл по эпохам и проверка градиентов. |
| [inference](mudakgpt/inference/) | Генерация с ограничением контекста и остановкой по EOS. |
| [checkpoints](mudakgpt/checkpoints/) | Чтение и запись весов, экспорт в GGUF. |

Для изменения глубины, ширины или числа голов используется [ModelConfig](mudakgpt/models/gpt/config.py).
Для экспериментов с блоком достаточно изменить [block.py](mudakgpt/models/gpt/block.py).
Module обходит вложенные слои и списки слоёв. Собственные параметры слоя и их градиенты
объявляются в `local_parameters()`. Порядок обхода важен для чтения старых весов V1.

## Обучение и запуск

Текст лежит в [data/train.txt](data/train.txt). Пустая строка разделяет абзацы, каждый
заканчивается токеном EOS. В ноутбуке по умолчанию 100 эпох. Последняя ячейка
перезаписывает `mudakV1.npz` и `tokenizer.json`. Эти файлы нужно хранить вместе.
Новые NPZ содержат конфигурацию и именованные веса. Старые архивы с ключами
`param_0`, `param_1` и далее читаются с конфигурацией V1. Состояние AdamW не сохраняется.

- `uv run python main.py` генерирует продолжение «Привет».
- `uv run python export_gguf.py` создаёт `mudakV1.gguf`. Размеры берутся из модели.
- `uv run python -m unittest discover -s tests` запускает тесты.
