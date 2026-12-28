# Дообучение по парам предпочтений

DPO повышает вероятность выбранного ответа относительно отклонённого с
поправкой на исходную модель. Для обучения нужны явно размеченные пары
`chosen` и `rejected` на один и тот же запрос. Из истории чатов такие метки
нужно получить отдельно. Чтобы обучить модель писать рецензии, задайте запрос
на рецензию и разметьте два текста рецензий по предпочтению.

## API

```python
dpo_loss(model, reference, prompt_ids, chosen_ids, rejected_ids, *, beta=0.1) -> float
dpo_step(model, reference, optimizer, prompt_ids, chosen_ids, rejected_ids,
         *, beta=0.1, max_grad_norm=None) -> float
```

Входы — непустые одномерные массивы NumPy с dtype `int64`. В `prompt_ids`
уже входят роль USER, вопрос, EOS и роль ASSISTANT. Каждый ответ содержит
только текст ответа и завершающий EOS. Код проверяет диапазон ID и совпадение
последних ID ответов. За выбор EOS и формат ролей отвечает вызывающий код.

Для каждого ответа вычисляется сумма логарифмов условных вероятностей его
токенов, включая EOS. Токены запроса служат контекстом. Первый токен ответа
предсказывается по логитам на последней позиции запроса. Вероятности запросов
в сумму не входят. Для каждого ответа из суммы policy вычитается сумма
reference. Loss равен `-logsigmoid(beta * (log_ratio_chosen - log_ratio_rejected))`.
При совпадающих весах он равен `log(2)`. Сумма сохраняет вклад каждого токена,
поэтому длина ответа может влиять на результат.

`dpo_step` обновляет policy один раз на пару и возвращает loss до обновления.
`max_grad_norm` ограничивает общую L2-норму накопленного градиента policy.
`dpo_loss` считает тот же loss без обновления весов и градиентов. Reference
создаётся отдельно и сохраняет исходные веса. Для NumPy используются `Mudak`
и `AdamW`, для PyTorch — `TorchMudak` и `torch.optim.AdamW`. Путь PyTorch
использует устройства соответствующих моделей и вычисляет reference под
`no_grad`. Путь NumPy загружает только собственные зависимости.

## Длинные примеры

Общий лимит входа — минимум `max_seq_len` у двух моделей. Пока ответ
помещается в окно, его токены оцениваются одним проходом по префиксу.
Для каждого последующего токена используется отдельное окно последних
`max_seq_len` предшествующих токенов. Если длинный уже сам запрос, первое
окно берётся с его конца. При лимите 128 окно содержит до 128 входных
токенов. Целевой токен может стоять сразу после окна. Каждый токен ответа
оценивается ровно один раз, включая EOS.

Окна начинают нумерацию позиций с нуля у обеих моделей и строятся по
одинаковому правилу для двух ответов. Ранние части истории постепенно
выходят из контекста. Каждый токен за пределами первого окна требует
дополнительного прохода модели. В PyTorch первый проход по окнам считает
loss и общий коэффициент градиента без графа. Затем policy повторяет
forward каждого окна и сразу выполняет backward. В памяти остаются
активации одного окна и накопленный градиент. После всех окон выполняются
одно ограничение нормы (если задано) и один шаг оптимизатора. Повторные
проходы предполагают детерминированный forward, как у Mudak и TorchMudak.

## Синтетический пример

```python
import numpy as np

from mudakgpt.models.gpt.config import mudak_v1_config
from mudakgpt.models.gpt.model import Mudak
from mudakgpt.posttraining.dpo import dpo_loss, dpo_step
from mudakgpt.training.adamw import AdamW

np.random.seed(7)
config = mudak_v1_config(vocab_size=16, max_seq_len=128, tie_weights=True)
policy = Mudak(config)
reference = Mudak(config)
for (source, _), (target, _) in zip(policy.parameters(), reference.parameters(), strict=True):
    target[...] = source

optimizer = AdamW(policy.parameters(), lr=3e-4, weight_decay=0.0)
# Условный словарь для одного учебного примера: EOS=0, USER=1, ASSISTANT=2.
prompt = np.array([1, 3, 4, 0, 2], dtype=np.int64)
chosen = np.array([5, 6, 0], dtype=np.int64)
rejected = np.array([7, 0], dtype=np.int64)

before = dpo_step(policy, reference, optimizer, prompt, chosen, rejected, max_grad_norm=1.0)
after = dpo_loss(policy, reference, prompt, chosen, rejected)
print(f"{before:.6f} -> {after:.6f}")
assert after < before
```

Пример проверяет направление одного обновления на учебной паре. Для оценки
качества нужны отдельные размеченные пары, отложенные от обучения.
