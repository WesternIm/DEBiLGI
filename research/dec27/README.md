# Опыты 27 декабря

Начинать с `NIGHT.md`. Прототипы стоят рядом с ботом и его код не меняют.

| Папка | Что внутри |
|---|---|
| `sleep/` | Родной сон бота живьём: день, ночь, утро |
| `meaning/` | Смысл как перемена, склейка, переспрос, одна жизнь, учёба без датасета, чат |
| `hormones/` | Ручки поверх настоящих игр бота, стайка доз, сон в играх |
| `address/` | Адреса вместо частот: правило, исключение, исключение исключения. Разбор слов на пяти языках, роли с голого текста |
| `letters/` | Прежние письма про время, дырку в событии и уши |

Числа каждого опыта в `README.md` его папки. Там всё подряд, вместе с пробами и неудачами.

## Данные

В репозиторий не положены. Папку с ними указать в `DEBILGI_LAB`, по умолчанию `/tmp`:

- `scone/`: github.com/clic-lab/scone
- `ud/UD_*`: github.com/UniversalDependencies (Russian-SynTagRus, Russian-Taiga, English-EWT, Turkish-BOUN, Kazakh-KTB, Chinese-GSDSimp)
- `tg/d.jsonl`: `telegram_dialogues_sample.jsonl` с Google Drive, папка `debilgi_data`
- `ent/open.json`: открытая часть пробного ЕНТ, у Коды

Нужны numpy и scipy. `sum.py`, `chsum.py`, `napsum.py` читают вывод прогонов из `/tmp`.
