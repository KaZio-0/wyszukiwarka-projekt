import json
import sqlite3
import time

from evaluation import oblicz_metryki
from search_engine import SearchEngine


def _utworz_baze(tmp_path):
    db_path = tmp_path / "test.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE ksiazki (
            id TEXT PRIMARY KEY,
            zrodlo TEXT,
            tytul TEXT,
            opis TEXT,
            autorzy TEXT,
            rok INTEGER,
            jezyk TEXT,
            tematy TEXT,
            popularnosc INTEGER,
            liczba_autorow INTEGER,
            liczba_tematow INTEGER,
            dlugosc_tekstu INTEGER,
            hash_tresci TEXT
        )
        """
    )
    dane = [
        ("1", "gutendex", "History of War", "European war history", '["Jan"]', 1920, "en", '["history"]', 50, 1, 1, 40, "h1"),
        ("2", "openlibrary", "Naval War", "Sea battles and war", '["Anna"]', 1950, "en", '["naval"]', 10, 1, 1, 35, "h2"),
        ("3", "gutendex", "Poetry", "Love poems", '["Piotr"]', 1880, "pl", '["poetry"]', 5, 1, 1, 20, "h3"),
    ]
    conn.executemany(
        "INSERT INTO ksiazki VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        dane,
    )
    conn.commit()
    conn.close()
    return str(db_path)


def test_boolean_and_not_and_filters(tmp_path):
    engine = SearchEngine(db_path=_utworz_baze(tmp_path))

    wyniki_and = engine.szukaj("history AND war", model="bm25", uzyj_cache=False)
    assert [d["id"] for d in wyniki_and] == ["1"]

    wyniki_not = engine.szukaj("war NOT naval", model="bm25", uzyj_cache=False)
    assert [d["id"] for d in wyniki_not] == ["1"]

    wyniki_filtr = engine.szukaj(
        "war", model="tfidf", filtry={"jezyk": "en", "rok_od": 1940}, uzyj_cache=False
    )
    assert [d["id"] for d in wyniki_filtr] == ["2"]


def test_cache_lru_and_ttl(tmp_path):
    engine = SearchEngine(db_path=_utworz_baze(tmp_path))
    engine._cache_max = 1
    engine._cache_ttl = 0.05

    engine.szukaj("war", model="bm25")
    engine.szukaj("war", model="bm25")
    assert engine.statystyki_cache()["hits"] == 1

    # Wyparcie LRU przez inne zapytanie
    engine.szukaj("poetry", model="bm25")
    engine.szukaj("war", model="bm25")
    assert engine.statystyki_cache()["misses"] == 3

    # Wygaśnięcie TTL
    time.sleep(0.06)
    engine.szukaj("war", model="bm25")
    assert engine.statystyki_cache()["misses"] == 4


def test_metryki_podstawowe():
    wyniki = [{"id": "1"}, {"id": "2"}, {"id": "3"}]
    metryki = oblicz_metryki(wyniki, ["1", "3"], k=3, qrels={"1": 3.0, "2": 0.0, "3": 2.0})
    assert metryki["precision_at_k"] == round(2 / 3, 4)
    assert metryki["rr"] == 1.0
    assert metryki["ndcg_at_10"] is not None
