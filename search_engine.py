import json
import re
import sqlite3
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import DB_PATH, TOP_K


class SearchEngine:
    """Wczytuje dokumenty z bazy, filtruje je oraz realizuje wyszukiwanie i ranking."""

    _TOKEN_RE = re.compile(r"[0-9a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+")

    def __init__(self, db_path: str = DB_PATH) -> None:
        """Inicjalizuje silnik wyszukiwania i przygotowuje struktury danych."""
        self.db_path = db_path
        self.dokumenty: list[dict[str, Any]] = self.wczytaj_dokumenty()

    @classmethod
    def _tokenizuj(cls, tekst: str) -> list[str]:
        """Dzieli tekst na znormalizowane tokeny do rankingu BM25."""
        if not tekst:
            return []
        return [t.lower() for t in cls._TOKEN_RE.findall(tekst)]

    @staticmethod
    def _parsuj_liste_json(wartosc: Any) -> list[str]:
        """Bezpiecznie parsuje pole JSON z listą napisów lub zwraca pustą listę."""
        if isinstance(wartosc, list):
            return [str(x) for x in wartosc if x]
        if not wartosc:
            return []
        try:
            dane = json.loads(wartosc)
            if isinstance(dane, list):
                return [str(x) for x in dane if x]
        except (TypeError, json.JSONDecodeError):
            pass
        return [str(wartosc)]

    @staticmethod
    def _buduj_fragment(tekst: str, zapytanie: str, dlugosc: int = 220) -> str:
        """Zwraca krótki fragment tekstu wokół pierwszego dopasowanego słowa."""
        if not tekst:
            return ""
        czysty = re.sub(r"\s+", " ", tekst).strip()
        if len(czysty) <= dlugosc:
            return czysty

        slowa = [s.lower() for s in re.findall(r"[0-9a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,}", zapytanie)]
        niski = czysty.lower()
        idx = -1
        for slowo in slowa:
            pos = niski.find(slowo)
            if pos != -1:
                idx = pos
                break

        if idx == -1:
            return czysty[:dlugosc].rstrip() + "..."

        start = max(0, idx - dlugosc // 3)
        koniec = min(len(czysty), start + dlugosc)
        fragment = czysty[start:koniec].strip()
        if start > 0:
            fragment = "..." + fragment
        if koniec < len(czysty):
            fragment = fragment + "..."
        return fragment

    def wczytaj_dokumenty(self) -> list[dict[str, Any]]:
        """Pobiera dokumenty (ksiazki) z bazy danych i normalizuje ich pola."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            cursor = conn.cursor()
            wiersze = cursor.execute(
                """
                SELECT
                    id, zrodlo, tytul, opis, autorzy, rok, jezyk,
                    tematy, popularnosc, liczba_autorow, liczba_tematow,
                    dlugosc_tekstu, hash_tresci
                FROM ksiazki
                """
            ).fetchall()
        finally:
            conn.close()

        dokumenty: list[dict[str, Any]] = []
        for row in wiersze:
            autorzy_lista = self._parsuj_liste_json(row["autorzy"])
            tematy_lista = self._parsuj_liste_json(row["tematy"])
            tytul = row["tytul"] or ""
            opis = row["opis"] or ""
            autorzy_str = ", ".join(autorzy_lista)
            tematy_str = ", ".join(tematy_lista)

            # Pole tekstowe łączące kluczowe atrybuty dokumentu pod indeksowanie/ranking
            tekst_indeksowany = " ".join(
                part for part in (tytul, tytul, autorzy_str, tematy_str, opis) if part
            )

            dokumenty.append(
                {
                    "id": row["id"],
                    "zrodlo": row["zrodlo"] or "",
                    "tytul": tytul,
                    "opis": opis,
                    "autorzy": autorzy_lista,
                    "autorzy_str": autorzy_str,
                    "rok": row["rok"],
                    "jezyk": (row["jezyk"] or "unknown").lower(),
                    "tematy": tematy_lista,
                    "tematy_str": tematy_str,
                    "popularnosc": int(row["popularnosc"] or 0),
                    "liczba_autorow": int(row["liczba_autorow"] or len(autorzy_lista)),
                    "liczba_tematow": int(row["liczba_tematow"] or len(tematy_lista)),
                    "dlugosc_tekstu": int(row["dlugosc_tekstu"] or len(f"{tytul} {opis}".strip())),
                    "hash_tresci": row["hash_tresci"] or "",
                    "_tekst": tekst_indeksowany,
                }
            )
        return dokumenty

    def filtruj_dokumenty(
        self, dokumenty: list[dict[str, Any]], filtry: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Ogranicza liste dokumentow do spelniajacych zadane kryteria filtrowania."""
        if not filtry:
            return list(dokumenty)

        jezyk = (filtry.get("jezyk") or "").strip().lower()
        zrodlo = (filtry.get("zrodlo") or "").strip().lower()
        autor = (filtry.get("autor") or "").strip().lower()
        rok_od = filtry.get("rok_od")
        rok_do = filtry.get("rok_do")
        rok_dokladny = filtry.get("rok")
        min_popularnosc = filtry.get("min_popularnosc")
        min_autorow = filtry.get("min_autorow")

        wynik: list[dict[str, Any]] = []
        for dok in dokumenty:
            if jezyk and jezyk != "all" and dok.get("jezyk") != jezyk:
                continue
            if zrodlo and zrodlo != "all" and (dok.get("zrodlo") or "").lower() != zrodlo:
                continue
            if autor and autor not in (dok.get("autorzy_str") or "").lower():
                continue

            rok = dok.get("rok")
            if rok_dokladny is not None and rok != int(rok_dokladny):
                continue
            if rok_od is not None and (rok is None or rok < int(rok_od)):
                continue
            if rok_do is not None and (rok is None or rok > int(rok_do)):
                continue

            if min_popularnosc is not None and int(dok.get("popularnosc") or 0) < int(min_popularnosc):
                continue
            if min_autorow is not None and int(dok.get("liczba_autorow") or 0) < int(min_autorow):
                continue

            wynik.append(dok)

        return wynik

    @staticmethod
    def _przygotuj_wyniki(
        zapytanie: str,
        dokumenty: list[dict[str, Any]],
        wyniki_surowe: np.ndarray,
        top_k: int,
        nazwa_modelu: str,
    ) -> list[dict[str, Any]]:
        """Sortuje dokumenty po wyniku podobieństwa i dołącza score oraz fragment."""
        if len(dokumenty) == 0 or top_k <= 0:
            return []

        indeksy_posortowane = np.argsort(-wyniki_surowe)
        rezultaty: list[dict[str, Any]] = []

        for idx in indeksy_posortowane:
            score = float(wyniki_surowe[idx])
            if score <= 0.0:
                continue
            dok = dict(dokumenty[int(idx)])
            dok.pop("_tekst", None)
            dok["score"] = round(score, 6)
            dok["model"] = nazwa_modelu
            dok["fragment"] = SearchEngine._buduj_fragment(
                dok.get("opis") or dok.get("tytul") or "",
                zapytanie,
            )
            rezultaty.append(dok)
            if len(rezultaty) >= top_k:
                break

        return rezultaty

    def rankuj_tfidf(
        self, zapytanie: str, dokumenty: list[dict[str, Any]], top_k: int = TOP_K
    ) -> list[dict[str, Any]]:
        """Ocenia i sortuje dokumenty wzgledem zapytania przy uzyciu modelu TF-IDF."""
        if not dokumenty or not (zapytanie or "").strip():
            return []

        korpus = [
            dok.get("_tekst")
            or " ".join(
                str(dok.get(pole) or "")
                for pole in ("tytul", "autorzy_str", "tematy_str", "opis")
            )
            for dok in dokumenty
        ]

        vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
        macierz_dok = vectorizer.fit_transform(korpus)
        wektor_zapytania = vectorizer.transform([zapytanie])
        podobienstwa = cosine_similarity(wektor_zapytania, macierz_dok).ravel()

        return self._przygotuj_wyniki(
            zapytanie=zapytanie,
            dokumenty=dokumenty,
            wyniki_surowe=podobienstwa,
            top_k=top_k,
            nazwa_modelu="tfidf",
        )

    def rankuj_bm25(
        self, zapytanie: str, dokumenty: list[dict[str, Any]], top_k: int = TOP_K
    ) -> list[dict[str, Any]]:
        """Ocenia i sortuje dokumenty wzgledem zapytania przy uzyciu algorytmu BM25."""
        if not dokumenty or not (zapytanie or "").strip():
            return []

        korpus_tokeny = [
            self._tokenizuj(
                dok.get("_tekst")
                or " ".join(
                    str(dok.get(pole) or "")
                    for pole in ("tytul", "autorzy_str", "tematy_str", "opis")
                )
            )
            for dok in dokumenty
        ]
        zapytanie_tokeny = self._tokenizuj(zapytanie)
        if not zapytanie_tokeny:
            return []

        bm25 = BM25Okapi(korpus_tokeny)
        wyniki = np.asarray(bm25.get_scores(zapytanie_tokeny), dtype=float)

        return self._przygotuj_wyniki(
            zapytanie=zapytanie,
            dokumenty=dokumenty,
            wyniki_surowe=wyniki,
            top_k=top_k,
            nazwa_modelu="bm25",
        )

    def szukaj(
        self,
        zapytanie: str,
        model: str = "bm25",
        filtry: dict[str, Any] | None = None,
        top_k: int = TOP_K,
    ) -> list[dict[str, Any]]:
        """Glowna metoda wyszukiwania laczaca filtrowanie z wybranym modelem rankingowym."""
        przefiltrowane = self.filtruj_dokumenty(self.dokumenty, filtry=filtry)
        if not przefiltrowane:
            return []

        wybrany_model = (model or "bm25").strip().lower()
        if wybrany_model == "tfidf":
            return self.rankuj_tfidf(zapytanie, przefiltrowane, top_k=top_k)
        if wybrany_model == "bm25":
            return self.rankuj_bm25(zapytanie, przefiltrowane, top_k=top_k)

        raise ValueError(f"Nieznany model rankingowy: '{model}'. Użyj 'tfidf' lub 'bm25'.")