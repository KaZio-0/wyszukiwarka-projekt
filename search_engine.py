import html
import json
import re
import sqlite3
from pathlib import Path
from typing import Any
import difflib
from collections import Counter


import numpy as np
import requests
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import DB_PATH, TOP_K


class SearchEngine:
    """Wczytuje dokumenty z bazy, filtruje je oraz realizuje wyszukiwanie i ranking."""

    _TOKEN_RE = re.compile(r"[0-9a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+")
    _DIFFS_URL = "https://lewoniewski.info/diffs.txt"

    def __init__(self, db_path: str = DB_PATH) -> None:
        """Inicjalizuje silnik wyszukiwania, lematyzację oraz indeksy raz przy starcie."""
        self.db_path = db_path
        self._mapa_lematow: dict[str, str] = self._zaladuj_slownik_lematow()
        self.dokumenty: list[dict[str, Any]] = self.wczytaj_dokumenty()
        self._id_to_idx: dict[str, int] = {
            str(dok.get("id")): idx for idx, dok in enumerate(self.dokumenty)
        }

        # Przetwarzamy korpus raz — wynik trafia jednocześnie do TF-IDF i BM25
        korpus_tokeny = [self._tokenizuj(dok.get("_tekst") or "") for dok in self.dokumenty]
        korpus_teksty = [" ".join(tokeny) for tokeny in korpus_tokeny]

        if korpus_teksty:
            self._tfidf_vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
            self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(korpus_teksty)
            self._bm25 = BM25Okapi(korpus_tokeny)
        else:
            self._tfidf_vectorizer = None
            self._tfidf_matrix = None
            self._bm25 = None

        self._cache: dict[tuple, list[dict[str, Any]]] = {}

        surowe_slowa = [
            w.lower()
            for dok in self.dokumenty
            for w in re.findall(
                r"[a-zA-Z]{3,}",
                f"{dok.get('tytul', '')} {dok.get('opis', '')} {dok.get('tematy_str', '')}",
            )
        ]
        self._licznik_termow = Counter(surowe_slowa)
        self._slownik_termow: list[str] = [
            t for t, ile in self._licznik_termow.most_common() if ile >= 5
        ]

    @classmethod
    def _zaladuj_slownik_lematow(cls, sciezka: Path | None = None) -> dict[str, str]:
        """Wczytuje słownik lematyzacji (forma -> baza) z pliku lokalnego lub z internetu."""
        plik = sciezka or Path(__file__).resolve().parent / "diffs.txt"
        if not plik.exists():
            try:
                resp = requests.get(cls._DIFFS_URL, timeout=10)
                resp.raise_for_status()
                plik.write_text(resp.text, encoding="utf-8")
            except requests.RequestException:
                return {}

        mapa: dict[str, str] = {}
        for linia in plik.read_text(encoding="utf-8").splitlines():
            czesci = linia.strip().split()
            if len(czesci) >= 2:
                mapa[czesci[0].lower()] = czesci[1].lower()
        return mapa

    def _tokenizuj(self, tekst: str) -> list[str]:
        """Dzieli tekst na małe tokeny i zamienia je na formy podstawowe ze słownika."""
        if not tekst:
            return []
        tokeny = [t.lower() for t in self._TOKEN_RE.findall(tekst)]
        if not self._mapa_lematow:
            return tokeny
        return [self._mapa_lematow.get(t, t) for t in tokeny]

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
    def _podswietl_slowa(fragment: str, slowa: list[str]) -> str:
        """Bezpiecznie ucieka HTML i owija dopasowane słowa w tagi <mark>."""
        bezpieczny = html.escape(fragment)
        if not slowa:
            return bezpieczny
        unikalne = sorted(set(slowa), key=len, reverse=True)
        wzorzec = re.compile(
            r"\b(" + "|".join(re.escape(s) for s in unikalne) + r")\b",
            flags=re.IGNORECASE,
        )
        return wzorzec.sub(r"<mark>\1</mark>", bezpieczny)

    @staticmethod
    def _buduj_fragment(tekst: str, zapytanie: str, dlugosc: int = 220) -> str:
        """Zwraca krótki fragment tekstu wokół pierwszego dopasowanego słowa z podświetleniem."""
        if not tekst:
            return ""
        czysty = re.sub(r"\s+", " ", tekst).strip()
        slowa = [s.lower() for s in re.findall(r"[0-9a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,}", zapytanie)]

        if len(czysty) <= dlugosc:
            return SearchEngine._podswietl_slowa(czysty, slowa)

        niski = czysty.lower()
        idx = -1
        for slowo in slowa:
            pos = niski.find(slowo)
            if pos != -1:
                idx = pos
                break

        if idx == -1:
            return SearchEngine._podswietl_slowa(czysty[:dlugosc].rstrip() + "...", slowa)

        start = max(0, idx - dlugosc // 3)
        koniec = min(len(czysty), start + dlugosc)
        fragment = czysty[start:koniec].strip()
        if start > 0:
            fragment = "..." + fragment
        if koniec < len(czysty):
            fragment = fragment + "..."
        return SearchEngine._podswietl_slowa(fragment, slowa)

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
        """Ogranicza listę dokumentów do spełniających zadane kryteria filtrowania."""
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

    def _pobierz_indeksy(self, dokumenty: list[dict[str, Any]]) -> list[int]:
        """Zwraca listę oryginalnych indeksów dokumentów w globalnym korpusie."""
        return [
            self._id_to_idx[str(dok.get("id"))]
            for dok in dokumenty
            if str(dok.get("id")) in self._id_to_idx
        ]

    def rankuj_tfidf(
        self, zapytanie: str, dokumenty: list[dict[str, Any]], top_k: int = TOP_K
    ) -> list[dict[str, Any]]:
        """Ocenia i sortuje dokumenty względem zlematyzowanego zapytania metodą TF-IDF."""
        if not dokumenty or not (zapytanie or "").strip() or self._tfidf_vectorizer is None:
            return []

        zapytanie_tokeny = self._tokenizuj(zapytanie)
        if not zapytanie_tokeny:
            return []

        indeksy = self._pobierz_indeksy(dokumenty)
        if not indeksy:
            return []

        wektor_zapytania = self._tfidf_vectorizer.transform([" ".join(zapytanie_tokeny)])
        podmacierz = self._tfidf_matrix[indeksy]
        podobienstwa = cosine_similarity(wektor_zapytania, podmacierz).ravel()
        dok_dopasowane = [self.dokumenty[i] for i in indeksy]

        return self._przygotuj_wyniki(
            zapytanie=zapytanie,
            dokumenty=dok_dopasowane,
            wyniki_surowe=podobienstwa,
            top_k=top_k,
            nazwa_modelu="tfidf",
        )

    def rankuj_bm25(
        self, zapytanie: str, dokumenty: list[dict[str, Any]], top_k: int = TOP_K
    ) -> list[dict[str, Any]]:
        """Ocenia i sortuje dokumenty względem zlematyzowanego zapytania metodą BM25."""
        if not dokumenty or not (zapytanie or "").strip() or self._bm25 is None:
            return []

        zapytanie_tokeny = self._tokenizuj(zapytanie)
        if not zapytanie_tokeny:
            return []

        indeksy = self._pobierz_indeksy(dokumenty)
        if not indeksy:
            return []

        wszystkie_wyniki = np.asarray(self._bm25.get_scores(zapytanie_tokeny), dtype=float)
        wyniki_podzbior = wszystkie_wyniki[indeksy]
        dok_dopasowane = [self.dokumenty[i] for i in indeksy]

        return self._przygotuj_wyniki(
            zapytanie=zapytanie,
            dokumenty=dok_dopasowane,
            wyniki_surowe=wyniki_podzbior,
            top_k=top_k,
            nazwa_modelu="bm25",
        )

    def popraw_zapytanie(self, zapytanie: str) -> str | None:
        """Zwraca poprawioną wersję zapytania na podstawie pełnych słów z korpusu."""
        tokeny = re.findall(r"[a-zA-Z]{2,}", zapytanie.lower())
        if not tokeny or not self._slownik_termow:
            return None

        poprawione: list[str] = []
        zmieniono = False

        for tok in tokeny:
            if tok in self._licznik_termow and self._licznik_termow[tok] >= 5:
                poprawione.append(tok)
                continue
            if len(tok) < 3:
                poprawione.append(tok)
                continue

            dopasowania = difflib.get_close_matches(tok, self._slownik_termow, n=5, cutoff=0.75)
            if dopasowania:
                najlepsze = max(dopasowania, key=lambda w: self._licznik_termow[w])
                poprawione.append(najlepsze)
                zmieniono = True
            else:
                poprawione.append(tok)

        return " ".join(poprawione) if zmieniono else None

    def szukaj(
            self,
            zapytanie: str,
            model: str = "bm25",
            filtry: dict[str, Any] | None = None,
            top_k: int = TOP_K,
    ) -> list[dict[str, Any]]:
        """Główna metoda wyszukiwania z prostym cache w pamięci."""
        wybrany_model = (model or "bm25").strip().lower()
        klucz_filtrow = tuple(sorted((k, str(v)) for k, v in (filtry or {}).items() if v is not None and v != ""))
        klucz_cache = (zapytanie.strip().lower(), wybrany_model, klucz_filtrow, int(top_k))

        if klucz_cache in self._cache:
            return self._cache[klucz_cache]

        przefiltrowane = self.filtruj_dokumenty(self.dokumenty, filtry=filtry)
        if not przefiltrowane:
            return []

        if wybrany_model == "tfidf":
            wyniki = self.rankuj_tfidf(zapytanie, przefiltrowane, top_k=top_k)
        elif wybrany_model == "bm25":
            wyniki = self.rankuj_bm25(zapytanie, przefiltrowane, top_k=top_k)
        else:
            raise ValueError(f"Nieznany model rankingowy: '{model}'. Użyj 'tfidf' lub 'bm25'.")

        if len(self._cache) >= 128:
            self._cache.pop(next(iter(self._cache)))
        self._cache[klucz_cache] = wyniki
        return wyniki

