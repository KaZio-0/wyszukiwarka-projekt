# Wyszukiwarka książek

**Autorzy:** Jakub Grzybowski, Daniel Kaźmierczak

Aplikacja webowa do przeszukiwania katalogu książek zbudowana w oparciu o **Flask** (`app.py`) i silnik informacyjno-wyszukiwawczy **SearchEngine** (`search_engine.py`), wspierająca dwa modele rankingowe (**Okapi BM25** oraz **TF-IDF**), filtrowanie wyników, operatory boolowskie, korektę literówek z podglądem na żywo, telemetrię SLA oraz moduł ewaluacji i wizualizacji (`evaluation.py`, `/wykresy`).

## Najważniejsze funkcje

* **Interfejs webowy i telemetria:**
  * backend we Flasku z wydzielonymi szablonami (`strona.html`, `wykresy.html`),
  * podświetlanie dopasowań we fragmentach (*snippet highlighting*),
  * telemetria opóźnień SLA (**P50 / P95 / P99** w ms) z endpointem `/api/sla` i stopką odświeżaną na żywo,
  * dedykowany raport i galeria wykresów `/wykresy` z podsumowaniem z raport_ewaluacji.json
* **Zbiór danych i przetwarzanie:**
  * **25 180** zaindeksowanych rekordów z dwóch niezależnych źródeł (**Gutendex** i **Open Library**) w `collector.py`,
  * przechowywanie w **SQLite** (tryb **WAL**, indeksy) oraz tabela książek z **13 kolumnami**,
  * deduplikacja dokładnych duplikatów przez **SHA-256** oraz czyszczenie/ekstrakcja pól wyrażeniami regularnymi (4 wzorce).
* **Wyszukiwanie i NLP:**
  * modele **TF-IDF** (`TfidfVectorizer`, n-gramy `(1, 2)`) oraz **Okapi BM25** (`rank_bm25`),
  * **6 filtrów** (`jezyk`, `zrodlo`, `autor`, `rok_od`, `rok_do`, `min_popularnosc`) i podstawowe zapytania boolowskie (**AND / OR / NOT**),
  * lematyzacja w **spaCy** (`en_core_web_sm`) z przyrostowym cache'owaniem tokenów.
* **Query Understanding i wyjaśnialność (`popraw_zapytanie()`):**
  * indeks znakowych 2-gramów + podobieństwo **Jaccarda** jako wstępny filtr kandydatów,
  * odległość **Damerau-Levenshteina** oraz częstość w korpusie jako kryterium rozstrzygające,
  * rozwijany podgląd wyliczeń dla zapytania użytkownika (`wyjasnij_korekte()`).
* **Pamięć podręczna (cache):**
  * lokalny cache w `search_engine.py` z jawną polityką **LRU + TTL** (`OrderedDict`, `_cache_ttl=300`) oraz pomiarem *Cache Hit Ratio*.
* **Ewaluacja i wykresy (`evaluation.py`):**
  * metryki binarne (**P@k**, **Recall@k**, **F1**, **F2**, **AP**, **MAP**) oraz — przy dostępnym `qrels.csv` — stopniowana relewancja (0–3), **kappa Cohena**, **DCG@k**, **NDCG@10** i **MRR**,
  * 6 wykresów diagnostycznych (m.in. czas odpowiedzi, porównanie jakości, histogram długości tekstów, rozkład języków, heatmapa korelacji oraz boxplot rozkładu opóźnień SLA).
