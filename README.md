# Cracken 1.0

Экспериментальная локальная JS conversational-модель с генерацией ответов, планированием и live streaming.

## Запуск

Node.js 20+; TensorFlow.js используется для обучения и локального инференса на CPU.

```bash
npm run build
npm start
```

## Архитектура модели

1. **Tokenizer** — превращает текст в идентификаторы символов.
2. **Token/position embeddings** — кодируют символы и их позиции.
3. **Decoder blocks** — causal multi-head self-attention, residual connections, layer normalization и feed-forward слои.
4. **Next-token objective** — обучение предсказывать следующий символ через Adam.
5. **Autoregressive inference** — модель последовательно генерирует продолжение с учётом контекста.

## API

- `GET /api/health` — состояние сервера.
- `POST /api/chat` — JSON `{"message":"...","history":[]}`; поток SSE.
- Для полного JSON-ответа можно передать `"stream":false`.

## Ограничения

Это ранняя компактная Transformer-модель, а не конкурент большим LLM. Качество зависит от объёма и чистоты обучающих данных, числа шагов и размера весов. Не называем её умной или готовой, пока не проверены loss и ответы на отложенных тестах.

## Собственная JavaScript-модель

Cracken больше не использует внешние LLM API. В каталоге `model/` находится собственная decoder-only Transformer-модель на TensorFlow.js:

- символьный токенизатор с BOS/EOS/UNK;
- token и position embeddings;
- causal multi-head self-attention;
- residual connections и layer normalization;
- feed-forward блоки;
- обучение предсказанию следующего токена через Adam;
- локальная генерация из собственных весов.

### Обучение

`npm run build` собирает базу знаний и обучает модель из текстовых пар в `data/*.json`. Настройки:

- `CRACKEN_STEPS` — число шагов (по умолчанию 1200);
- `CRACKEN_BATCH` — размер batch (по умолчанию 8);
- `CRACKEN_CONTEXT` — длина контекста (по умолчанию 64);
- `CRACKEN_LR` — learning rate (по умолчанию 0.001).

После обучения создаются `model/tokenizer.json` и `model/weights.json`. Они нужны runtime для локальной генерации.

После запуска открой `/api/health`. Для нейросетевого режима поле `engine` должно быть `native-js-transformer`, а `nativeModelLoaded` — `true`. Если весов нет, сервер честно показывает `fallback-rules`; это не LLM.

**Ограничение ранней версии:** это компактная экспериментальная модель, обучаемая с нуля на собственном корпусе. Символьная токенизация и небольшой корпус не обеспечат качество больших современных LLM. Нужны больше качественных данных, длительное обучение и проверка на отдельной выборке.

## Render

В Render выбери **New → Blueprint**, подключи репозиторий и ветку `main`. Blueprint использует `render.yaml`.
