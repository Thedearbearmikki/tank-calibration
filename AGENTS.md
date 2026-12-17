# AGENTS.md — памятка для ИИ-агентов

Проект обрабатывает лазерные сканы вертикальных стальных резервуаров и считает
градуировочные таблицы по ГОСТ 8.570-2000 и ГОСТ Р 8.996-2020. Python 3.13.

## Окружение и команды

- Зависимости: `python -m pip install -r requirements.txt`
  (numpy, pandas, scipy, openpyxl, python-docx, pytest).
- Тесты: `python -m pytest -q` — перед каждым PR все тесты должны проходить.
  Один тест в `tests/test_report.py` пропускается, если не установлен LibreOffice, — это нормально.
- Скрипты запускаются из корня репозитория через `python -m scripts.<имя> ...`;
  примеры команд — в `README.md` и `docs/*.md`.
- Результаты расчётов пишутся в `out/` (в git не коммитится).

## Структура

- `tank_calibration/io/` — чтение съёмок: `survey.py` (несколько резервуаров), `read_scan.py` (один резервуар).
- `tank_calibration/filtering/` — отсев выбросов.
- `tank_calibration/geometry/` — ось, наклон, цилиндр, профиль радиусов.
- `tank_calibration/gost/` — расчёты по ГОСТ: пояса, вместимость, неопределённость, днище, 3D-модель.
- `tank_calibration/report/` — документы Word/Excel по формам ГОСТ Р 8.996 и ГОСТ 8.570.
- `scripts/` — CLI-точки входа (`process_scan`, `process_survey`, `gost_belts`,
  `check_coverage`, `tank_params`, `calibration_table`).
- `tests/` — pytest; `docs/` — описание методик и форматов; `data/` — примеры съёмок и параметров.

## Правила работы

1. Перед началом работы — `git pull` на `main` и новая ветка от `main`.
2. Одна задача — одна ветка: `fix/...`, `feat/...`, `docs/...`, `refactor/...`.
3. Изменения — минимальные и точечные, в стиле окружающего кода; не трогать несвязанное.
   Docstrings и комментарии в коде — по-английски, документация в `docs/` — по-русски.
4. Перед коммитом запускать `python -m pytest -q`.
5. Автор коммитов — `Thedearbearmikki <197581498+Thedearbearmikki@users.noreply.github.com>`
   (настроено локально в репозитории).
6. Публикация изменений: `git push -u origin <ветка>` → `gh pr create` →
   `gh pr merge --squash --delete-branch` → `git checkout main && git pull`.
   Владелец просит сливать PR в `main` сразу после создания; CI в репозитории нет,
   поэтому проверки — только локальные тесты.
7. Формулы и правила сверять с `docs/*.md` и ГОСТ; при изменении расчётов
   обновлять соответствующую документацию и тесты.
