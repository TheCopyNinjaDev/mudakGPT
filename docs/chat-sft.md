# Дообучение на диалогах

SFT продолжает обучение с существующего NumPy-чекпойнта. Диалог состоит из пар сообщений `user` и `assistant`. Каждая пара кодируется как `USER → текст → EOS → ASSISTANT → ответ → EOS`. Текст проходит через обычный BPE. Даже строка `<|assistant|>` внутри сообщения кодируется как текст.

`prepare_chat_model(model, tokenizer)` добавляет два ID в конец словаря и расширяет входную матрицу эмбеддингов и выходную проекцию с сохранением старых весов, смещений и связки весов при `tie_weights=True`. Функция меняет переданные объекты на месте, возвращает их и допускает повторный вызов. Создавайте оптимизатор и переносите модель в PyTorch после подготовки. Сохраняйте итоговые `tokenizer.json` и NPZ вместе.

## Пример на NumPy

Исходная папка `base-model` содержит совместимые `weights.npz` и `tokenizer.json`. В примере оба диалога синтетические.

```python
from pathlib import Path

import numpy as np

from mudakgpt.checkpoints.weights import load_model, save_weights
from mudakgpt.data.tokenizer import Tokenizer
from mudakgpt.posttraining.chat import prepare_chat_model
from mudakgpt.posttraining.sft import iter_sft_examples, sft_loss, sft_step
from mudakgpt.training.adamw import AdamW

source = Path("base-model")
tokenizer = Tokenizer.load(source / "tokenizer.json")
model = load_model(source / "weights.npz", tokenizer.vocab_size)
model, tokenizer = prepare_chat_model(model, tokenizer)
optimizer = AdamW(model.parameters(), lr=3e-4)

train_dialogue = [
    {"role": "user", "content": "Сколько будет два плюс два?"},
    {"role": "assistant", "content": "Четыре."},
]
validation_dialogue = [
    {"role": "user", "content": "Сколько будет три плюс два?"},
    {"role": "assistant", "content": "Пять."},
]

for _ in range(3):
    for x, y, mask in iter_sft_examples(tokenizer, train_dialogue, model.config.max_seq_len):
        sft_step(model, optimizer, x, y, mask, max_grad_norm=1.0)

validation = list(iter_sft_examples(tokenizer, validation_dialogue, model.config.max_seq_len))
x, y, mask = map(np.stack, zip(*validation))
print("Validation loss", sft_loss(model, x, y, mask))

output = Path("chat-model")
output.mkdir(exist_ok=True)
tokenizer.save(output / "tokenizer.json")
save_weights(model, output / "weights.npz")
```

Для запроса на генерацию `encode_prompt(tokenizer, prompt)` возвращает NumPy-массив `int64` от USER до ASSISTANT включительно. `encode_response(tokenizer, response)` возвращает текст ответа и EOS.

## Окна и маска

`iter_sft_examples(tokenizer, messages, max_seq_len)` выдаёт тройки `(x, y, mask)` из одномерных массивов одинаковой длины. `y` сдвинут на один токен относительно `x`. В цели входят все токены ответов и завершающий EOS каждого ответа ровно по одному разу. Предыдущие сообщения и ответы могут повторяться в контексте. В длинном ответе окна перекрываются, чтобы сохранить левый контекст. Слишком далёкая часть истории обрезается. Справа окна дополняются EOS с выключенной маской.

`sft_step(model, optimizer, x, y, mask, *, max_grad_norm=None)` обновляет параметры и возвращает ошибку до шага. `sft_loss(model, x, y, mask)` вычисляет ошибку для проверки. Обе функции принимают одно окно или батч и усредняют ошибку по активным целям. При пустой маске ошибка равна нулю, шаг оптимизатора пропускается. Для метрики по нескольким батчам взвешивайте их ошибки по числу активных целей.

С отдельным бэкендом PyTorch подготовленную модель можно передать в `TorchMudak(model, device)` и вызвать те же функции с оптимизатором `torch.optim.AdamW`. Обновления идут на устройстве модели через autograd. Для NumPy установка PyTorch не требуется.
