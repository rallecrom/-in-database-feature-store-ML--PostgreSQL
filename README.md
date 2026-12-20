# In-database Feature Store на PostgreSQL

Курсовая работа по дисциплине «Программные средства манипулирования данными» (РТУ МИРЭА, БСБО-50-24).

Feature store для ML-пайплайнов, реализованный **внутри PostgreSQL**: метаданные признаков, история значений (offline),
таблица последних значений (online), point-in-time сборка обучающих выборок и материализация написаны на SQL/PL/pgSQL.
Python используется как тонкий клиент и для ML-примера (антифрод на синтетических данных).
Проверено на PostgreSQL 16, совместимо с 17 и 18 (используются только стандартные возможности).

## Возможности

| Функция | Назначение |
|---|---|
| `fs.register_feature_group(...)` | регистрирует группу признаков и создаёт таблицы offline/online |
| `fs.build_training_set(...)` | обучающая выборка по принципу point-in-time (`LATERAL`, учитывает TTL) |
| `fs.materialize_online(...)` | перенос последних значений в online (`INSERT ... ON CONFLICT DO UPDATE`) |
| `fs.get_online_features(...)` | чтение признаков сущности для онлайн-предсказания (`jsonb`) |
| `fs.data_quality_report(...)` | пропуски и диапазоны значений по каждому признаку |

## Структура

```
sql/01_schema.sql        метаданные (entity, feature_group, feature_definition, operation_log)
sql/02_functions.sql     функции feature store
fsclient/                Python-клиент (psycopg)
scripts/generate_data.py генератор данных антифрода
scripts/run_pipeline.py  сквозной ML-пример
scripts/demo.py          пошаговая демонстрация (для видео), ключ --pause
scripts/benchmark.py     бенчмарки online-чтения и сборки выборок
tests/                   pytest-тесты корректности
results/                 результаты бенчмарков (CSV)
```

## Запуск на Windows (PowerShell)

1. Создайте базу (порт 5432 или 5433 — смотря какая версия PostgreSQL, 17 или 18):
   ```powershell
   psql -U postgres -p 5432 -c "CREATE DATABASE featurestore"
   ```
2. Установите зависимости:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Укажите подключение (пароль и порт замените на свои):
   ```powershell
   $env:FS_DSN = "postgresql://postgres:ПАРОЛЬ@localhost:5432/featurestore"
   ```
4. Запуск:
   ```powershell
   python scripts/run_pipeline.py     # ML-пример
   python scripts/demo.py --pause     # пошаговая демонстрация (Enter — следующий шаг)
   python -m pytest -q tests          # тесты
   python scripts/benchmark.py        # бенчмарки -> results/benchmark_pgNN.csv
   ```

Скрипты пересоздают схемы `fs`, `fs_data`, `demo` — используйте отдельную базу.

## Как это работает

- **Offline:** `fs_data.<группа>_offline (entity_id, event_ts, признаки)` — вся история значений.
- **Point-in-time:** для каждой строки меток берётся последнее значение признака с `event_ts <= метка.event_ts`,
  так что информация из будущего не попадает в обучение. Режим `p_leaky => true` нужен только для сравнения.
- **Online:** `fs_data.<группа>_online (entity_id PK, ...)` — одна строка на сущность;
  материализация не перезаписывает более новые значения.
- **TTL:** значение старше срока годности не используется ни в обучающей выборке, ни в online.

## Авторы

Демина П. М., Армашура А. С. Руководитель — Котилевец И. Д.
