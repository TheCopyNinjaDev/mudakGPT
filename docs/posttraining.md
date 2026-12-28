# Локальное дообучение mudakGPT

После слияния зависимостей из таблицы запустите `uv sync` в корне репозитория и используйте Python из окружения проекта. `python -m mudakgpt.posttraining --help` и справка подкоманд работают на чистом master. Команда обучения при отсутствии нужного кода указывает номер PR.

| Порядок | PR | Что используется |
| --- | --- | --- |
| 1 | [#9](https://github.com/TheCopyNinjaDev/mudakGPT/pull/9) | Выбор устройства, PyTorch, совместимые NPZ и генерация |
| 2 | [#5](https://github.com/TheCopyNinjaDev/mudakGPT/pull/5) | Ролевой шаблон, расширение модели, маска SFT |
| 3 | [#8](https://github.com/TheCopyNinjaDev/mudakGPT/pull/8) | Локальный импорт и разбиение по сессиям |
| 4 | [#7](https://github.com/TheCopyNinjaDev/mudakGPT/pull/7) | DPO |
| 5 | [#6](https://github.com/TheCopyNinjaDev/mudakGPT/pull/6) | REINFORCE и правила награды |
| 6 | Этот PR | CLI и ноутбук |

## Свои чаты и базовая модель

Укажите исходный NPZ и именно его `tokenizer.json`. Импорт принимает явный файл или каталог JSONL. Сначала запустите импорт с `--dry-run` и проверьте счётчики. Затем повторите команду без `--dry-run` и вручную проверьте `train.jsonl`, `val.jsonl` и `preferences.jsonl` перед обучением. Фильтрация импорта использует эвристики и может пропустить чувствительные данные. Храните выгрузки, модели и результаты генерации локально. CLI обрабатывает содержимое чатов как текст и правила награды как JSON. Сетевых запросов и исполнения кода из сообщений нет.

В [posttraining.ipynb](../posttraining.ipynb) есть тот же сценарий. Выберите устройство и этап, заполните пути и запустите команду кнопкой. Для импорта сначала включён сухой режим. Обычный **Run All** только показывает форму. В поле **Лимит строк** для SFT, DPO и RL значение **8** (по умолчанию) берёт первые восемь непустых строк каждого набора для пробы. Значение **0** обрабатывает все строки и запускает CLI без `--limit`. При отрицательном значении форма показывает ошибку до запуска команды.

## Воспроизводимый пример на выдуманных данных

Запускайте из корня репозитория после активации окружения. Имена каталогов в примере относительные.

```sh
mkdir -p toy/source
cat > toy/source/chats.jsonl <<'JSONL'
{"session_id":"toy-a","messages":[{"role":"user","content":"1+1?"},{"role":"assistant","content":"2"}]}
{"session_id":"toy-b","messages":[{"role":"user","content":"2+2?"},{"role":"assistant","content":"4"}]}
{"prompt":"1+1?","chosen":"2","rejected":"3"}
JSONL
printf '%s\n' '{"prompt":"1+1?","reward":{"exact_match":"2"}}' > toy/reward.jsonl
printf '%s\n' '1+1?' > toy/prompt.txt

python -m mudakgpt.posttraining import --input toy/source --output-dir toy/data --dry-run
python -m mudakgpt.posttraining import --input toy/source --output-dir toy/data
```

Здесь ожидается одна строка обучения, одна строка валидации и одна вручную размеченная пара. После проверки файлов запустите SFT на поставляемой базовой модели.

```sh
python -m mudakgpt.posttraining sft --data toy/data/train.jsonl --val-data toy/data/val.jsonl \
  --weights mudakV1.npz --tokenizer tokenizer.json --output-dir toy/sft \
  --device cpu --seed 42 --epochs 2 --lr 0.0003 --batch-size 2 --limit 2
```

Для прогона со случайной моделью уберите `--weights` и `--tokenizer`. CLI обучит BPE по тренировочным строкам. `--num-merges` и `--max-seq-len` задают число слияний нового BPE и контекст новой модели соответственно. При загрузке существующей модели SFT добавляет два ролевых токена, сохраняя прежние ID и параметры, и повторно использует ролевые ID при продолжении обучения.

DPO и RL можно запустить независимо с SFT-чекпойнта. Каждый этап пишет `model.npz` и `tokenizer.json` в новый каталог. Сохраняйте их вместе. Повторный запуск требует нового `--output-dir`.

```sh
python -m mudakgpt.posttraining dpo --data toy/data/preferences.jsonl \
  --weights toy/sft/model.npz --tokenizer toy/sft/tokenizer.json \
  --output-dir toy/dpo --device cpu --limit 1

python -m mudakgpt.posttraining rl --data toy/reward.jsonl \
  --weights toy/sft/model.npz --tokenizer toy/sft/tokenizer.json \
  --output-dir toy/rl --device cpu --limit 1 --samples 4 --max-new-tokens 4

python -m mudakgpt.posttraining chat --weights toy/dpo/model.npz \
  --tokenizer toy/dpo/tokenizer.json --prompt-file toy/prompt.txt \
  --device cpu --max-new-tokens 8
```

## Что проверять по итогам

- SFT принимает `messages` с чередующимися парами `user` и `assistant`. Длинные ответы разбиваются на окна. Потеря считается на токенах ответа, включая EOS. Для валидации используйте отдельные сессии. Импорт группирует сессии до записи JSONL. При ручном разделении сохраняйте `session_id` для проверки пересечения сессий в CLI. Если валидация есть, сохраняется эпоха с минимальным средним loss по целевым токенам. Без валидации сохраняется последняя эпоха.
- DPO требует размеченных троек `prompt/chosen/rejected`. Сравнение идёт с замороженной копией входной модели. Длинные отклики оцениваются скользящим окном. Пустой `preferences.jsonl` требует ручной разметки.
- RL принимает `prompt` и объект `reward`. Доступны `exact_match`, `required_phrases`, `forbidden_phrases`, `min_chars`, `max_chars`. Правила сравнивают буквальный текст. Длинный запрос усекается с сохранением ролевого шаблона. `updates` и `total_updates` считают выполненные обновления, а `steps` показывает попытки. При одинаковых наградах внутри группы из нескольких ответов сигнал равен нулю. В крошечном примере ноль обновлений ожидаем.
- `chat` форматирует запрос ролевыми токенами SFT и печатает сгенерированный ответ до EOS или лимита. Одну строку ввода можно передать через текстовый файл.
- `--device auto` выбирает CUDA, затем Metal, затем NumPy на CPU. Для явного выбора есть `cpu`, `cuda` и `metal`. `--seed` задаёт начальное состояние генераторов. Результаты между бэкендами могут различаться. `--limit` ограничивает число непустых JSONL-строк каждого набора для пробы. Окна SFT обрабатываются порциями заданного размера, а строки набора хранятся в памяти.
- Диалоги обучают модель отвечать в формате диалога. Для роли критика нужны свои примеры рецензий, критерии качества и разметка предпочтений. Модель крошечная. Пример проверяет работу команд и файлов, а качество ответов нужно оценивать отдельно на отложенных примерах.
