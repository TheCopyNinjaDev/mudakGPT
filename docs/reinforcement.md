# Дообучение с REINFORCE

`rl_step` генерирует несколько продолжений одного запроса из текущей модели и делает один шаг оптимизатора по их наградам. Вызов повторяют с новыми запросами и свежими выборками. Историю чатов можно использовать для подготовки запросов и явных критериев. Сама история не сообщает, какие ответы удачны. Сбор данных и обучение отдельного критика остаются за пределами этого API.

## Поле JSON `reward`

Передайте объект `record["reward"]` в `make_reward(spec: dict) -> Callable[[str], float]`. Объект должен содержать хотя бы один критерий.

| Поле | Значение и проверка |
| --- | --- |
| `exact_match` | Строка. Полное совпадение с ответом, включая пробелы и регистр. Допустима пустая строка. |
| `required_phrases` | Непустой массив непустых строк. Каждая уникальная фраза должна встретиться как подстрока. |
| `forbidden_phrases` | Непустой массив непустых строк. Каждая уникальная фраза должна отсутствовать. |
| `min_chars` | Неотрицательное целое число. Нижняя граница длины включительно. |
| `max_chars` | Неотрицательное целое число. Верхняя граница длины включительно. |

Каждая проверка даёт +1 за выполнение или −1 за нарушение. Итог — среднее по проверкам в диапазоне [−1, 1]. Длина измеряется в кодовых точках Unicode. Поиск подстрок учитывает регистр. Неизвестные поля и неверные типы вызывают `ValueError`.

```json
{"reward": {"exact_match": "A"}}
```

```json
{"reward": {"required_phrases": ["Готово"], "forbidden_phrases": ["Ошибка"], "max_chars": 100}}
```

Подстроки и ограничения длины оценивают только заявленные свойства. Формулировки можно подобрать под критерий, так что рост награды сам по себе ничего не говорит о фактической правильности или качестве ответов в других задачах. Для результатов внешней оценки можно передать собственную функцию `reward_fn(answer)` с конечным числовым результатом. Встроенный оценщик выполняет только сравнения строк и длины.

## Шаг обучения

```python
rl_step(model, optimizer, tokenizer, prompt_ids, reward_fn,
        *, max_new_tokens=32, num_samples=4, max_grad_norm=None) -> dict
```

`prompt_ids` — непустой одномерный `np.ndarray` с типом `int64`. Если токенизатор объявляет `assistant_token_id`, последний ID должен совпадать с ним. Токенизатор предоставляет `eos_token_id` и `decode(np.ndarray)`. Оставьте хотя бы одну позицию контекста для ответа. Поддерживаются `Mudak` с NumPy AdamW и отдельно доступный `TorchMudak` с оптимизатором PyTorch. PyTorch импортируется только в соответствующей ветке. Для Torch выборка и вычисление градиентов идут на устройстве модели, декодирование и вызов награды — в Python.

Недоступные токены ролей исключаются из распределения перед нормализацией. Выборка заканчивается на EOS или когда исчерпаны бюджет ответа либо контекст. EOS учитывается в градиенте, а функция награды получает декодированный ответ без EOS. Каждому продолжению соответствует сумма логарифмов вероятностей сэмплированных токенов. Градиент функции потерь вычисляется только по этим действиям. Запрос даёт контекст, и параметры, участвующие в его представлении, могут получить градиент через ответ.

Для каждого ответа baseline — средняя награда остальных ответов этого запроса. При одной выборке baseline равен нулю. Вычитание baseline сохраняет направление градиента в среднем и даёт преимущество ответам с большей наградой. Если при нескольких выборках все награды равны, градиент награды равен нулю. Сам оптимизатор может обновлять параметры за счёт накопленного момента или weight decay.

Возвращаются числовые поля `loss`, `mean_reward`, `grad_norm` до ограничения, `mean_response_tokens` с учётом EOS и `num_samples`. `loss` — среднее по продолжениям величины `-(reward - baseline) * sum(log_prob)`. По значению этого loss нельзя сравнивать качество ответов между шагами. Для воспроизводимости задайте seed NumPy или PyTorch перед обучением.

## Синтетический пример

```python
import numpy as np

from mudakgpt.models.gpt.config import ModelConfig
from mudakgpt.models.gpt.model import Mudak
from mudakgpt.posttraining.reward import make_reward
from mudakgpt.posttraining.rl import rl_step
from mudakgpt.training.adamw import AdamW


class DemoTokenizer:
    eos_token_id = 0
    user_token_id = 3
    assistant_token_id = 4

    def decode(self, ids):
        return "".join(" AB"[i] for i in ids)


np.random.seed(23)
model = Mudak(ModelConfig(5, 8, 5, 2, 12, 1))
model.lm_head.weight.fill(0)  # Равные начальные вероятности для демонстрации.
optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0)
prompt_ids = np.array([3, 2, 4], dtype=np.int64)
reward_fn = make_reward({"exact_match": "A"})

def probability_of_a():
    logits = model.forward(prompt_ids)[-1, :3]
    exps = np.exp(logits - logits.max())
    return float(exps[1] / exps.sum())


before = probability_of_a()
for _ in range(25):
    metrics = rl_step(model, optimizer, DemoTokenizer(), prompt_ids, reward_fn,
                      max_new_tokens=1, num_samples=16, max_grad_norm=1.0)
print(before, probability_of_a(), metrics)
```
