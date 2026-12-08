import sqlite3

from config import DB_PATH, TOP_K


class SearchEngine:
    """Wczytuje dokumenty z bazy, filtruje je oraz realizuje wyszukiwanie i ranking."""

    def __init__(self, db_path: str = DB_PATH) -> None:
        """Inicjalizuje silnik wyszukiwania i przygotowuje struktury danych."""
        pass

    def wczytaj_dokumenty(self) -> list[dict]:
        """Pobiera dokumenty (ksiazki) z bazy danych."""
        pass

    def filtruj_dokumenty(self, dokumenty: list[dict], filtry: dict | None = None) -> list[dict]:
        """Ogranicza liste dokumentow do spelniajacych zadane kryteria filtrowania."""
        pass

    def rankuj_tfidf(self, zapytanie: str, dokumenty: list[dict], top_k: int = TOP_K) -> list[dict]:
        """Ocenia i sortuje dokumenty wzgledem zapytania przy uzyciu modelu TF-IDF."""
        pass

    def rankuj_bm25(self, zapytanie: str, dokumenty: list[dict], top_k: int = TOP_K) -> list[dict]:
        """Ocenia i sortuje dokumenty wzgledem zapytania przy uzyciu algorytmu BM25."""
        pass

    def szukaj(
        self,
        zapytanie: str,
        model: str = "bm25",
        filtry: dict | None = None,
        top_k: int = TOP_K,
    ) -> list[dict]:
        """Glowna metoda wyszukiwania laczaca filtrowanie z wybranym modelem rankingowym."""
        pass