# Детальное объяснение алгоритмов CREATE и CURATE

## 📝 Что делает приложение в целом

Synthetic Data Kit берет документ (PDF, текст, видео) и генерирует **обучающие данные** для fine-tuning языковых моделей.

**Пример:**
```
Входной документ: "Машинное обучение.pdf" (100 страниц)
            ↓
CREATE → 100 пар вопрос-ответ для обучения модели
            ↓
CURATE → Фильтрация: только 70 качественных пар
            ↓
Готовые данные для fine-tuning
```

---

# 1️⃣ АЛГОРИТМ CREATE

## Что делает CREATE?

**CREATE генерирует синтетические обучающие данные из документа.**

### Типы данных, которые можно генерировать:

1. **QA (Question-Answer)** - пары вопрос-ответ
2. **CoT (Chain-of-Thought)** - примеры с пошаговыми рассуждениями
3. **Summary** - краткое резюме документа
4. **Multimodal-QA** - вопросы по тексту и изображениям

---

## 🔍 Алгоритм CREATE для QA (самый популярный режим)

### Шаг 1: Чтение документа

```python
# Код: create.py:82-86
if file_path.endswith(".lance"):
    dataset = load_lance_dataset(file_path)
    documents = dataset.to_table().to_pylist()
else:
    documents = [{"text": read_json(file_path), "image": None}]
```

**Что происходит:**
- Загружается текст из файла
- Если это Lance формат (бинарный) - парсится
- Если обычный текст - читается как есть

**Пример:**
```
Входной файл: machine_learning.txt
Размер: 50,000 символов
Текст: "Машинное обучение — это раздел искусственного интеллекта..."
```

---

### Шаг 2: Генерация краткого резюме (summary)

```python
# Код: qa_generator.py:34-82
def generate_summary(self, document_text: str, rolling_summary: Optional[bool] = False) -> str:
    if rolling_summary:
        # Для ОЧЕНЬ больших документов
        summary_per_chunk = []
        chunks = split_into_chunks(document_text, chunk_size=8000, overlap=0)

        for chunk in chunks:
            messages = [
                {"role": "system", "content": "Суммаризируй этот текст"},
                {"role": "user", "content": chunk}
            ]
            new_summary = self.client.chat_completion(messages, temperature=0.1)
            summary_per_chunk.append(new_summary)

        # Суммаризируем все куски еще раз
        summary = self.generate_summary(" ".join(summary_per_chunk), rolling_summary=False)
    else:
        # Для небольших документов (<8000 символов)
        messages = [
            {"role": "system", "content": "Суммаризируй этот документ"},
            {"role": "user", "content": document_text[:8000]}
        ]
        summary = self.client.chat_completion(messages, temperature=0.1)

    return summary
```

**Что происходит:**
1. **Если документ маленький (<8000 символов):**
   - Отправляется весь текст модели
   - Модель генерирует краткое резюме (2-3 предложения)

2. **Если документ большой (>8000 символов):**
   - Разбивается на куски по 8000 символов
   - Каждый кусок суммаризируется отдельно
   - Все мини-резюме объединяются и суммаризируются еще раз

**Пример:**
```
Входной текст: "Машинное обучение — это раздел искусственного интеллекта,
который изучает методы построения алгоритмов..." (50,000 символов)

↓ Разбивается на 7 кусков по 8000 символов

Кусок 1 → Summary 1: "Введение в ML, основные концепции"
Кусок 2 → Summary 2: "Supervised learning методы"
Кусок 3 → Summary 3: "Unsupervised learning"
...
Кусок 7 → Summary 7: "Deep learning и нейросети"

↓ Все 7 резюме объединяются и суммаризируются еще раз

Финальное резюме: "Документ описывает машинное обучение от основ до
deep learning, включая supervised и unsupervised методы."
```

**Зачем нужно резюме?**
- Это резюме включается в промпт для генерации QA пар
- Помогает модели понять контекст документа
- Генерирует более релевантные вопросы

---

### Шаг 3: Разбиение текста на чанки (chunks)

```python
# Код: text.py:11-35
def split_into_chunks(text: str, chunk_size: int = 4000, overlap: int = 200) -> List[str]:
    paragraphs = text.split("\n\n")  # Разбиваем по параграфам
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) > chunk_size and current_chunk:
            # Текущий кусок заполнен, сохраняем
            chunks.append(current_chunk)

            # Оставляем последние 3 предложения для контекста (overlap)
            sentences = current_chunk.split('. ')
            if len(sentences) > 3:
                current_chunk = '. '.join(sentences[-3:]) + "\n\n" + para
            else:
                current_chunk = para
        else:
            if current_chunk:
                current_chunk += "\n\n" + para
            else:
                current_chunk = para

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
```

**Что происходит:**
1. Документ разбивается на параграфы (по `\n\n`)
2. Параграфы группируются в куски по ~4000 символов
3. **Важно:** Последние 3 предложения каждого куска копируются в начало следующего (overlap)

**Зачем overlap?**
- Чтобы вопросы на стыке кусков имели контекст
- Предотвращает потерю информации

**Пример:**
```
Документ: 50,000 символов

↓ Разбивается на чанки

Чанк 1 (4000 символов):
"Машинное обучение — это... supervised learning включает..."

Чанк 2 (4000 символов):
"...supervised learning включает...  [OVERLAP]
Unsupervised learning отличается тем, что..."

Чанк 3 (4000 символов):
"...кластеризация является примером... [OVERLAP]
Deep learning использует нейронные сети..."

...

Итого: ~13 чанков
```

---

### Шаг 4: Генерация QA пар для каждого чанка

```python
# Код: qa_generator.py:84-231
def generate_qa_pairs(self, document_text: str, summary: str, num_pairs: int = 25):
    # Конфигурация
    chunk_size = 4000
    overlap = 200
    batch_size = 32

    # Разбиваем текст
    chunks = split_into_chunks(document_text, chunk_size=chunk_size, overlap=overlap)

    # Сколько пар генерировать на каждый кусок?
    pairs_per_chunk = max(1, round(num_pairs / len(chunks)))

    # Подготавливаем промпты для ВСЕХ кусков
    all_messages = []
    for i, chunk in enumerate(chunks):
        qa_prompt = f"""
        Ты создаешь пары вопрос-ответ для обучения модели.

        Документ о: {summary[:100]}

        Создай {pairs_per_chunk} качественных пар вопрос-ответ на основе ТОЛЬКО этого текста:

        {chunk}

        Верни ТОЛЬКО валидный JSON:
        [
          {{"question": "Вопрос?", "answer": "Ответ."}},
          ...
        ]
        """

        messages = [{"role": "system", "content": qa_prompt}]
        all_messages.append(messages)

    # Обрабатываем в батчах
    all_qa_pairs = []

    for batch_start in range(0, len(chunks), batch_size):
        batch_end = min(batch_start + batch_size, len(chunks))
        batch_messages = all_messages[batch_start:batch_end]

        # ⚠️ УЗКОЕ МЕСТО: Здесь отправляются запросы к LLM
        batch_responses = self.client.batch_completion(
            batch_messages,
            temperature=0.7,
            batch_size=batch_size
        )

        # Парсим ответы
        for response in batch_responses:
            chunk_pairs = parse_qa_pairs(response)  # Извлекаем JSON из ответа
            all_qa_pairs.extend(chunk_pairs)

            # Останавливаемся, если достигли цели
            if len(all_qa_pairs) >= num_pairs:
                break

    return all_qa_pairs
```

**Что происходит:**

1. **Подготовка промптов:**
   - Для каждого чанка создается промпт
   - Промпт включает: краткое резюме документа + текст чанка + инструкцию сгенерировать N пар

2. **Батчевая обработка:**
   - Промпты группируются в батчи по 32 штуки
   - Батч отправляется в LLM API
   - **ПРОБЛЕМА:** Для vLLM запросы обрабатываются последовательно! (узкое место)

3. **Парсинг ответов:**
   - LLM возвращает JSON вида `[{"question": "...", "answer": "..."}, ...]`
   - JSON парсится и пары добавляются в общий список

4. **Остановка по достижению цели:**
   - Если сгенерировано достаточно пар (например, 100), обработка останавливается

**Пример:**

```
Цель: 100 пар вопрос-ответ
Чанков: 13
Пар на чанк: 100/13 ≈ 8 пар

↓ Подготовка промптов

Промпт для Чанка 1:
"Документ о: Машинное обучение от основ до deep learning
Создай 8 пар вопрос-ответ на основе:
'Машинное обучение — это раздел ИИ...'"

Промпт для Чанка 2:
"Документ о: Машинное обучение от основ до deep learning
Создай 8 пар вопрос-ответ на основе:
'Supervised learning включает методы...'"

... (еще 11 промптов)

↓ Отправка в LLM (батч 32 промпта)

LLM обрабатывает все 13 промптов → возвращает ответы

↓ Парсинг ответов

Ответ на Чанк 1:
[
  {"question": "Что такое машинное обучение?", "answer": "Это раздел ИИ..."},
  {"question": "Какие бывают типы ML?", "answer": "Supervised, unsupervised..."},
  ...  (8 пар)
]

Ответ на Чанк 2:
[
  {"question": "Что такое supervised learning?", "answer": "Это метод, где..."},
  ...  (8 пар)
]

↓ Объединение

Итого: 104 пары (стоп, достигли 100)
Финальный результат: 100 пар вопрос-ответ
```

---

### Шаг 5: Сохранение результата

```python
# Код: create.py:106-116
result = {
    "summary": summary,
    "qa_pairs": all_qa_pairs
}

output_path = f"{base_name}_qa_pairs.json"
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(result, f, indent=2)
```

**Формат выходного файла:**
```json
{
  "summary": "Документ описывает машинное обучение от основ до deep learning.",
  "qa_pairs": [
    {
      "question": "Что такое машинное обучение?",
      "answer": "Машинное обучение — это раздел искусственного интеллекта..."
    },
    {
      "question": "Какие бывают типы обучения?",
      "answer": "Существует supervised learning, unsupervised learning..."
    },
    ...  // еще 98 пар
  ]
}
```

---

## 🎯 Алгоритм CREATE для CoT (Chain-of-Thought)

CoT генерирует примеры с **пошаговыми рассуждениями**.

### Отличия от QA:

```python
# Код: cot_generator.py:55-109
def generate_cot_examples(self, document_text: str, num_examples: int = 5):
    # Если документ маленький (<8000 символов)
    if len(document_text) < 8000:
        prompt = f"""
        Создай {num_examples} примеров с пошаговыми рассуждениями на основе:

        {document_text}

        Формат:
        [
          {{
            "question": "Сложный вопрос?",
            "reasoning": "Шаг 1: ... Шаг 2: ... Шаг 3: ...",
            "answer": "Финальный ответ"
          }}
        ]
        """

        response = self.client.chat_completion([{"role": "system", "content": prompt}])
        return parse_json_output(response)

    # Если документ большой - используется chunking (как в QA)
    else:
        return self._generate_with_chunking(document_text, num_examples)
```

**Пример CoT примера:**
```json
{
  "question": "Почему градиентный спуск работает для обучения нейросетей?",
  "reasoning": "Шаг 1: Нейросеть - это функция с параметрами (весами). Шаг 2: Мы хотим минимизировать ошибку (loss). Шаг 3: Градиент показывает направление наибольшего роста loss. Шаг 4: Двигаясь в противоположном направлении, мы уменьшаем loss.",
  "answer": "Градиентный спуск работает потому, что он итеративно двигает параметры в направлении, которое уменьшает ошибку."
}
```

---

## 📊 Временная диаграмма CREATE (QA)

```
Документ: 50KB, Цель: 100 пар

0:00 ━━━ Чтение документа (мгновенно)
0:00 ━━━ Генерация summary
0:00    └─ API вызов → LLM генерирует резюме (5 сек)
0:05 ━━━ Разбиение на 13 чанков (2 сек)
0:07 ━━━ Подготовка 13 промптов (мгновенно)
0:07 ━━━ Батчевая обработка
0:07    ├─ Батч 1: Чанки 1-13 (все помещаются в batch_size=32)
0:07    │  ⚠️ УЗКОЕ МЕСТО: Для vLLM запросы идут ПОСЛЕДОВАТЕЛЬНО
0:07    │  ├─ Чанк 1  → LLM (2 сек) ▓▓
0:09    │  ├─ Чанк 2  → LLM (2 сек) ▓▓
0:11    │  ├─ Чанк 3  → LLM (2 сек) ▓▓
...     │  ...
0:33    │  └─ Чанк 13 → LLM (2 сек) ▓▓
0:35 ━━━ Парсинг 13 JSON ответов (5 сек)
0:40 ━━━ Сохранение в файл (мгновенно)

ИТОГО: ~40 секунд (в реальности 200-400 сек из-за больших документов)
```

---

# 2️⃣ АЛГОРИТМ CURATE

## Что делает CURATE?

**CURATE оценивает качество сгенерированных QA пар и фильтрует плохие.**

Цель: оставить только **высококачественные** пары для обучения модели.

---

## 🔍 Пошаговый алгоритм CURATE

### Шаг 1: Загрузка QA пар из файла

```python
# Код: curate.py:48-73
with open(input_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

qa_pairs = data.get("qa_pairs", [])
summary = data.get("summary", "")

# Если нет QA пар, но есть CoT примеры - конвертируем
cot_examples = data.get("cot_examples", [])
if cot_examples and not qa_pairs:
    qa_pairs = []
    for example in cot_examples:
        qa_pair = {
            "question": example.get("question", ""),
            "answer": example.get("answer", ""),
            "reasoning": example.get("reasoning", "")
        }
        qa_pairs.append(qa_pair)
```

**Что происходит:**
- Читается JSON файл, созданный командой `create`
- Извлекаются QA пары (или CoT примеры)
- Извлекается резюме документа

**Пример входного файла:**
```json
{
  "summary": "Документ про ML",
  "qa_pairs": [
    {"question": "Что такое ML?", "answer": "Раздел ИИ"},
    {"question": "Сколько типов?", "answer": "Два: supervised и unsupervised"},
    {"question": "Асдфасдф?", "answer": "Непонятно"},  // Плохая пара
    ...  // еще 97 пар
  ]
}
```

---

### Шаг 2: Разбиение на батчи

```python
# Код: curate.py:111-123
batch_size = 8  # По умолчанию

# Разбиваем QA пары на батчи
batches = []
for i in range(0, len(qa_pairs), batch_size):
    batch = qa_pairs[i:i+batch_size]
    batches.append(batch)

# Для 100 пар → 13 батчей (12 по 8 пар + 1 батч с 4 парами)
```

**Зачем батчи?**
- Отправлять 100 пар за раз - слишком много для LLM
- Батч по 8 пар - оптимальный размер для качественной оценки

---

### Шаг 3: Подготовка промптов для оценки

```python
# Код: curate.py:108-123
rating_prompt_template = """
Ты — эксперт по оценке качества обучающих данных.

Оцени каждую пару вопрос-ответ по шкале 1-10:
- 1-3: Очень плохо (нерелевантно, бессмысленно)
- 4-6: Посредственно (неполный ответ, неточности)
- 7-8: Хорошо (корректный, полный ответ)
- 9-10: Отлично (идеальный ответ, детальный)

Вот пары:
{pairs}

Верни JSON:
[
  {{"question": "...", "answer": "...", "rating": 8}},
  ...
]
"""

# Подготовка промптов для каждого батча
all_messages = []
for batch in batches:
    batch_json = json.dumps(batch, indent=2)
    rating_prompt = rating_prompt_template.format(pairs=batch_json)
    messages = [{"role": "system", "content": rating_prompt}]
    all_messages.append(messages)
```

**Пример промпта:**

```
Ты — эксперт по оценке качества обучающих данных.

Оцени каждую пару:

[
  {
    "question": "Что такое машинное обучение?",
    "answer": "Машинное обучение — это раздел искусственного интеллекта, который изучает методы..."
  },
  {
    "question": "Сколько типов обучения?",
    "answer": "Два"
  },
  {
    "question": "Асдфасдф?",
    "answer": "Непонятно"
  },
  ...  // еще 5 пар
]

Верни JSON с рейтингами 1-10.
```

---

### Шаг 4: Отправка батчей в LLM для оценки

```python
# Код: curate.py:154-260
filtered_pairs = []
total_score = 0
total_evaluated = 0

# Обрабатываем батчи
for batch_start in range(0, len(all_messages), inference_batch):
    batch_end = min(batch_start + inference_batch, len(all_messages))
    current_batch = all_messages[batch_start:batch_end]

    # ⚠️ УЗКОЕ МЕСТО: Запросы к vLLM последовательно
    batch_responses = client.batch_completion(
        current_batch,
        temperature=0.1,  # Низкая температура для стабильных оценок
        batch_size=inference_batch
    )

    # Обрабатываем ответы
    for j, response in enumerate(batch_responses):
        original_batch = batches[batch_start + j]

        # Парсим рейтинги из JSON ответа
        rated_batch = parse_ratings(response, original_batch)

        for pair in rated_batch:
            if "rating" in pair:
                rating = pair["rating"]
                total_score += rating
                total_evaluated += 1

                # Фильтруем по порогу
                if rating >= threshold:  # threshold = 7.0 по умолчанию
                    filtered_pairs.append(pair)
```

**Что происходит:**

1. **Отправка батчей:**
   - Каждый батч (8 пар) отправляется в LLM
   - LLM оценивает качество каждой пары (1-10)
   - **ПРОБЛЕМА:** Для vLLM запросы идут последовательно!

2. **Парсинг оценок:**
   - LLM возвращает JSON с рейтингами
   - Функция `parse_ratings()` извлекает оценки (пробует 7 разных методов парсинга!)

3. **Фильтрация:**
   - Пары с рейтингом ≥ 7.0 сохраняются
   - Остальные отбрасываются

**Пример ответа LLM:**
```json
[
  {
    "question": "Что такое машинное обучение?",
    "answer": "Машинное обучение — это раздел искусственного интеллекта...",
    "rating": 9
  },
  {
    "question": "Сколько типов обучения?",
    "answer": "Два",
    "rating": 5
  },
  {
    "question": "Асдфасдф?",
    "answer": "Непонятно",
    "rating": 1
  },
  ...
]
```

**Фильтрация (threshold=7.0):**
- Пара 1: рейтинг 9 → ✅ Сохранена
- Пара 2: рейтинг 5 → ❌ Отброшена
- Пара 3: рейтинг 1 → ❌ Отброшена

---

### Шаг 5: Расчет метрик

```python
# Код: curate.py:272-277
metrics = {
    "total": len(qa_pairs),                              # 100 пар
    "filtered": len(filtered_pairs),                      # 70 пар
    "retention_rate": len(filtered_pairs) / len(qa_pairs), # 0.70 (70%)
    "avg_score": total_score / total_evaluated             # 6.8
}
```

**Пример метрик:**
```
Всего пар: 100
Прошли фильтр: 70
Процент сохранения: 70%
Средняя оценка: 6.8
```

---

### Шаг 6: Конвертация в формат диалога

```python
# Код: curate.py:285
conversations = convert_to_conversation_format(filtered_pairs)
```

**Что происходит:**
- QA пары конвертируются в формат диалога для обучения

**Пример конвертации:**

QA формат:
```json
{
  "question": "Что такое ML?",
  "answer": "Раздел ИИ",
  "rating": 9
}
```

Conversation формат:
```json
[
  {"role": "system", "content": "You are a helpful AI assistant..."},
  {"role": "user", "content": "Что такое ML?"},
  {"role": "assistant", "content": "Раздел ИИ"}
]
```

---

### Шаг 7: Сохранение результата

```python
# Код: curate.py:302-322
result = {
    "summary": summary,
    "qa_pairs": filtered_pairs,      # Только пары с рейтингом ≥ 7
    "conversations": conversations,   # В формате для обучения
    "metrics": metrics
}

output_path = f"{base_name}_cleaned.json"
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(result, f, indent=2)
```

**Формат выходного файла:**
```json
{
  "summary": "Документ про ML",
  "qa_pairs": [
    {
      "question": "Что такое машинное обучение?",
      "answer": "Машинное обучение — это раздел ИИ...",
      "rating": 9
    },
    ...  // еще 69 пар (всего 70)
  ],
  "conversations": [
    [
      {"role": "system", "content": "You are a helpful AI assistant..."},
      {"role": "user", "content": "Что такое машинное обучение?"},
      {"role": "assistant", "content": "Машинное обучение — это раздел ИИ..."}
    ],
    ...  // еще 69 диалогов
  ],
  "metrics": {
    "total": 100,
    "filtered": 70,
    "retention_rate": 0.7,
    "avg_score": 6.8
  }
}
```

---

## 📊 Временная диаграмма CURATE

```
Входные данные: 100 QA пар
Батч размер: 8 пар
Количество батчей: 13

0:00 ━━━ Чтение файла (мгновенно)
0:00 ━━━ Разбиение на 13 батчей (мгновенно)
0:00 ━━━ Подготовка промптов (мгновенно)
0:00 ━━━ Батчевая оценка
0:00    ⚠️ УЗКОЕ МЕСТО: Для vLLM запросы ПОСЛЕДОВАТЕЛЬНО
0:00    ├─ Батч 1 (8 пар)  → LLM оценка (3 сек) ▓▓▓
0:03    ├─ Батч 2 (8 пар)  → LLM оценка (3 сек) ▓▓▓
0:06    ├─ Батч 3 (8 пар)  → LLM оценка (3 сек) ▓▓▓
...     ...
0:36    └─ Батч 13 (4 пары) → LLM оценка (3 сек) ▓▓▓
0:39 ━━━ Парсинг JSON (избыточный, 10 сек) 🟠
0:49 ━━━ Конвертация в conversation формат (мгновенно)
0:49 ━━━ Сохранение (мгновенно)

ИТОГО: ~50 секунд (в реальности 50-100 сек)
```

---

## 🎯 Полный пример: от документа до готовых данных

```
ВХОДНЫЕ ДАННЫЕ:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Файл: machine_learning.pdf (100 страниц, ~50KB текста)

КОМАНДА 1: CREATE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
$ synthetic-data-kit create machine_learning.txt --type qa --num-pairs 100

Шаг 1: Генерация summary (5 сек)
   "Документ описывает ML от основ до deep learning"

Шаг 2: Разбиение на 13 чанков (2 сек)
   Чанк 1: "Машинное обучение — это..."
   Чанк 2: "Supervised learning включает..."
   ...

Шаг 3: Генерация QA пар (200-400 сек) ⚠️ МЕДЛЕННО
   Чанк 1 → 8 пар
   Чанк 2 → 8 пар
   ...
   Итого: 104 пары → обрезаем до 100

ВЫХОД:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Файл: machine_learning_qa_pairs.json
{
  "summary": "...",
  "qa_pairs": [ ... 100 пар ... ]
}

КОМАНДА 2: CURATE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
$ synthetic-data-kit curate machine_learning_qa_pairs.json --threshold 7.0

Шаг 1: Загрузка 100 пар

Шаг 2: Разбиение на 13 батчей по 8 пар

Шаг 3: Оценка каждого батча (50-100 сек) ⚠️ МЕДЛЕННО
   Батч 1: Пары 1-8 → Рейтинги: [9, 5, 8, 7, 3, 9, 6, 8]
   Батч 2: Пары 9-16 → Рейтинги: [7, 4, 9, 8, 5, 7, 9, 6]
   ...

Шаг 4: Фильтрация (threshold=7.0)
   Пара 1: рейтинг 9 → ✅
   Пара 2: рейтинг 5 → ❌
   Пара 3: рейтинг 8 → ✅
   ...
   Итого: 70 пар прошли фильтр

ВЫХОД:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Файл: machine_learning_cleaned.json
{
  "summary": "...",
  "qa_pairs": [ ... 70 пар ... ],
  "conversations": [ ... 70 диалогов ... ],
  "metrics": {
    "total": 100,
    "filtered": 70,
    "retention_rate": 0.7,
    "avg_score": 6.8
  }
}

ИТОГО: 5-10 минут от PDF до готовых обучающих данных
```

---

## 🚨 Основные узкие места

### CREATE:
1. **Последовательная обработка батчей** (vLLM)
   - 13 чанков × 2 сек = 26 сек
   - Могло бы быть: 2 сек (все параллельно)
   - **Замедление: 13x**

2. **Неэффективное разбиение на чанки**
   - O(n²) конкатенации строк
   - **Замедление: 2-5x для больших документов**

### CURATE:
1. **Последовательная обработка батчей** (vLLM)
   - 13 батчей × 3 сек = 39 сек
   - Могло бы быть: 3 сек (все параллельно)
   - **Замедление: 13x**

2. **Избыточный парсинг JSON**
   - 7 разных методов парсинга пробуются последовательно
   - **Замедление: 1.2-1.5x**

---

## 💡 Итоговая схема

```
┌──────────────────────────────────────────────────────────────┐
│                  SYNTHETIC DATA KIT                           │
│                  Полный конвейер                              │
└──────────────────────────────────────────────────────────────┘

1. INGEST (парсинг)
   PDF/HTML/TXT → Текст в Lance формат
   ⏱️ ~5 сек

2. CREATE (генерация)
   Текст → Summary → Чанки → QA пары
   ⏱️ ~200-400 сек ⚠️ МЕДЛЕННО

   Алгоритм:
   ├─ Summary: LLM суммаризирует документ
   ├─ Chunking: Разбивка на куски 4KB с overlap
   ├─ QA Generation: Для каждого чанка → N пар вопрос-ответ
   └─ Batching: Обработка батчами по 32 промпта

3. CURATE (фильтрация)
   QA пары → Оценка качества → Фильтр → Готовые данные
   ⏱️ ~50-100 сек ⚠️ МЕДЛЕННО

   Алгоритм:
   ├─ Batching: Разбивка на батчи по 8 пар
   ├─ Rating: LLM оценивает каждую пару (1-10)
   ├─ Filtering: Только пары с рейтингом ≥ threshold
   └─ Conversion: QA → Conversation формат

4. SAVE-AS (конвертация)
   Готовые данные → Alpaca/ChatML/FT формат
   ⏱️ <1 сек

ИТОГО: ~5-10 минут для 100 пар из 50KB документа
```
