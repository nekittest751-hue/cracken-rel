# Cracken Distributed 1.0

Экспериментальный синхронный data-parallel trainer для GPT-модели Cracken.

## Подготовка
1. Сначала обучите обычную модель Cracken, чтобы появились файлы model/weights.json и model/tokenizer.json.
2. На машине-координаторе установите зависимости проекта: npm install.
3. Запустите координатор: node distributed/coordinator.js.
4. Откройте http://HOST:8787/ на каждом устройстве и подключитесь к адресу координатора.

## Настройки
- DIST_PORT — порт (8787).
- DIST_MIN_WORKERS — сколько Worker-ов собрать перед обновлением (по умолчанию 1).
- DIST_BATCH — batch на одно устройство (по умолчанию 2).
- DIST_LR — learning rate (0.0002).

## API
- POST /api/worker/register — регистрация.
- POST /api/worker/task — выдача текущих весов и batch.
- POST /api/worker/gradients — приём градиентов и синхронное обновление Adam.
- GET /api/status — состояние сети.
- GET / — браузерный Worker UI.

Worker запускает тот же decoder-only Transformer, вычисляет градиенты по своему batch и отправляет их координатору. Координатор усредняет градиенты и обновляет глобальные параметры. Checkpoint сохраняется в model/weights.distributed.json каждые 10 обновлений.

## Ограничения MVP
Это экспериментальный MVP. Используйте доверенную сеть: аутентификация Worker-ов, TLS, rate limiting и криптографическая проверка отправителей пока не реализованы. Не открывайте порт в публичный интернет без защищённого reverse proxy и авторизации.
