from config import TOP_K
from search_engine import SearchEngine


def wczytaj_zapytania_testowe() -> list[dict]:
    """Zwraca zestaw zapytan testowych wraz z oczekiwanymi trafieniami do ewaluacji."""
    pass


def oblicz_metryki(wyniki: list[dict], oczekiwane: list[str], k: int = TOP_K) -> dict:
    """Liczy miary jakosci wyszukiwania (np. precyzja, pelnosc) dla pojedynczego zapytania."""
    pass


def zmierz_wydajnosc(engine: SearchEngine, zapytania: list[dict], model: str) -> dict:
    """Mierzy czasy odpowiedzi i zbiera statystyki dzialania wskazanego modelu."""
    pass


def generuj_wykresy(wyniki_ewaluacji: dict) -> None:
    """Tworzy i zapisuje wykresy porownawcze dla modeli oraz analizowanego zbioru."""
    pass


def uruchom_ewaluacje() -> None:
    """Przeprowadza pelna ewaluacje modeli wyszukiwawczych i generuje raport/wykresy."""
    pass


if __name__ == "__main__":
    pass