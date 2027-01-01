# Cracken Distributed 1.0

Экспериментальный синхронный data-parallel trainer для GPT-модели Cracken.

## Render deployment
Создай отдельный Web Service из этого же репозитория:
- Build command: npm install --no-audit --no-fund
- Start command: npm run distributed
- Environment: DIST_SECRET = длинный случайный секрет; DIST_MIN_WORKERS = число одновременно подключённых устройств (1 или больше).

Не используй для этого сервиса старый build command Cracken: он запускает обычное длительное обучение. Координатор сам создаст токенизатор и случайную начальную модель, если готовых model/weights.json и model/tokenizer.json нет.

После запуска открой URL Render. На каждом устройстве открой тот же URL, введи адрес координатора и тот же DIST_SECRET, затем нажми «Подключить».

## Настройки
- PORT — автоматически задаётся Render; локально можно использовать DIST_PORT (8787).
- DIST_SECRET — общий секрет для регистрации и отправки градиентов.
- DIST_MIN_WORKERS — сколько Worker-ов собрать перед обновлением (по умолчанию 1; для двух одновременно подключённых устройств укажи 2).
- DIST_BATCH — batch на одно устройство (по умолчанию 2).
- DIST_LR — learning rate (0.0002).
- CRACKEN_VOCAB — целевой размер словаря при первой инициализации (4096).

## API
- POST /api/worker/register — регистрация.
- POST /api/worker/task — выдача текущих весов и batch.
- POST /api/worker/gradients — приём градиентов и синхронное обновление Adam.
- GET /api/status — состояние сети.
- GET / — браузерный Worker UI.

Worker запускает тот же decoder-only Transformer, вычисляет градиенты по своему batch и отправляет координатору. Координатор усредняет градиенты и обновляет глобальные параметры. Checkpoint сохраняется в model/weights.json каждые 10 обновлений, поэтому обычный Cracken runtime использует актуальные веса.

## Важные ограничения
Это экспериментальный MVP. Используйте доверенную сеть. На публичном Render-сервисе обязательно задайте DIST_SECRET. Render filesystem может быть временным без подключённого persistent disk: для сохранения прогресса между перезапусками нужно подключить диск или регулярно экспортировать model/weights.json. TLS предоставляется Render. Публичный worker-код загружается с CDN TensorFlow.js.
