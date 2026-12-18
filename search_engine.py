import html
import json
import re
import sqlite3
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import requests
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import DB_PATH, TOP_K


def _k_gramy(slowo: str, k: int = 2) -> set[str]:
    """Zwraca zbiór znakowych k-gramów dla danego wyrazu."""
    if len(slowo) < k:
        return {slowo} if slowo else set()
    return {slowo[i : i + k] for i in range(len(slowo) - k + 1)}


def _podobienstwo_jaccarda(s1: str, s2: str, k: int = 2) -> float:
    """Oblicza współczynnik podobieństwa Jaccarda dla zbiorów k-gramów."""
    zbior1 = _k_gramy(s1, k)
    zbior2 = _k_gramy(s2, k)
    suma = len(zbior1 | zbior2)
    return len(zbior1 & zbior2) / suma if suma > 0 else 0.0


def _odleglosc_damerau_levenshteina(s1: str, s2: str) -> int:
    """Oblicza odległość Damerau-Levenshteina metodą programowania dynamicznego."""
    n, m = len(s1), len(s2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            koszt = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,          # usunięcie
                dp[i][j - 1] + 1,          # wstawienie
                dp[i - 1][j - 1] + koszt,  # zamiana / dopasowanie
            )
            if (
                i > 1
                and j > 1
                and s1[i - 1] == s2[j - 2]
                and s1[i - 2] == s2[j - 1]
            ):
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 1)  # transpozycja

    return dp[n][m]


class SearchEngine:
    """Wczytuje dokumenty z bazy, filtruje je oraz realizuje wyszukiwanie i ranking."""

    _TOKEN_RE = re.compile(r"[0-9a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+")
    _SLOWO_RE = re.compile(r"[0-9a-zA-ZÀ-ž]+")
    _BOOL_OP_RE = re.compile(r"\s+(AND|OR|NOT)\s+")
    _DIFFS_URL = "https://lewoniewski.info/diffs.txt"

    def __init__(self, db_path: str = DB_PATH) -> None:
        """Inicjalizuje silnik wyszukiwania, lematyzację oraz indeksy raz przy starcie."""
        self.db_path = db_path
        self._mapa_lematow: dict[str, str] = self._zaladuj_slownik_lematow()
        self.dokumenty: list[dict[str, Any]] = self.wczytaj_dokumenty()
        self._id_to_idx: dict[str, int] = {
            str(dok.get("id")): idx for idx, dok in enumerate(self.dokumenty)
        }

        # Przetwarzamy korpus raz — wynik trafia jednocześnie do TF-IDF, BM25 i filtrów boolowskich
        korpus_tokeny = [self._tokenizuj(dok.get("_tekst") or "") for dok in self.dokumenty]
        self._korpus_token_sets: list[set[str]] = [set(t) for t in korpus_tokeny]
        korpus_teksty = [" ".join(tokeny) for tokeny in korpus_tokeny]

        if korpus_teksty:
            self._tfidf_vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
            self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(korpus_teksty)
            self._bm25 = BM25Okapi(korpus_tokeny)
        else:
            self._tfidf_vectorizer = None
            self._tfidf_matrix = None
            self._bm25 = None

        self._cache: OrderedDict[tuple, tuple[float, list[dict[str, Any]]]] = OrderedDict()
        self._cache_max = 128
        self._cache_ttl = 300.0
        self._cache_hits = 0
        self._cache_misses = 0

        # Słownik do korekty literówek z surowych, pełnych wyrazów (przed lematyzacją)
        surowe_slowa = [
            w.lower()
            for dok in self.dokumenty
            for w in self._SLOWO_RE.findall(
                f"{dok.get('tytul', '')} {dok.get('autorzy_str', '')} "
                f"{dok.get('opis', '')} {dok.get('tematy_str', '')}"
            )
            if w.isalpha() and len(w) >= 3
        ]
        self._licznik_termow = Counter(surowe_slowa)
        self._slownik_termow: list[str] = [
            t for t, ile in self._licznik_termow.most_common() if ile >= 5
        ]
        self._indeks_2gramow: dict[str, set[str]] = defaultdict(set)
        for slowo in self._slownik_termow:
            for gram in _k_gramy(slowo, k=2):
                self._indeks_2gramow[gram].add(slowo)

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

        # Wyciągamy słowa z zapytania, pomijając operatory AND/OR oraz termy po NOT
        tokeny = re.findall(r"[0-9a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,}", zapytanie)
        slowa: list[str] = []
        pomin_nastepne = False
        for tok in tokeny:
            upper = tok.upper()
            if upper == "NOT":
                pomin_nastepne = True
                continue
            if upper in {"AND", "OR"}:
                continue
            if pomin_nastepne:
                pomin_nastepne = False
                continue
            slowa.append(tok.lower())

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
        """Poprawia literówki: indeks 2-gramów + Jaccard -> Damerau-Levenshtein + częstość."""
        tokeny = [t.lower() for t in self._SLOWO_RE.findall(zapytanie) if t.isalnum()]
        if not tokeny or not self._slownik_termow:
            return None

        poprawione: list[str] = []
        zmieniono = False

        for tok in tokeny:
            # Zachowujemy cyfry, bardzo krótkie tokeny oraz znane słowa ze słownika
            if not tok.isalpha() or len(tok) < 3 or self._licznik_termow.get(tok, 0) >= 5:
                poprawione.append(tok)
                continue

            max_dystans = 1 if len(tok) <= 4 else 2
            prog_jaccard = 0.1 if len(tok) <= 5 else 0.2

            # 1. Kandydaci z indeksu 2-gramów + filtracja współczynnikiem Jaccarda
            kandydaci: set[str] = set()
            for gram in _k_gramy(tok, k=2):
                kandydaci.update(self._indeks_2gramow.get(gram, ()))

            ocenieni = [
                (j, w)
                for w in kandydaci
                if abs(len(w) - len(tok)) <= max_dystans
                and (j := _podobienstwo_jaccarda(tok, w, k=2)) >= prog_jaccard
            ]
            ocenieni.sort(key=lambda item: (-item[0], -self._licznik_termow[item[1]]))
            top_kandydaci = [w for _, w in ocenieni[:500]]

            # Awaryjnie dla krótkich słów (np. "fro" -> "for", gdy brak wspólnych 2-gramów)
            if not top_kandydaci and len(tok) <= 5:
                top_kandydaci = [
                    w for w in self._slownik_termow if abs(len(w) - len(tok)) <= max_dystans
                ]

            # 2. Damerau-Levenshtein na wybranych kandydatach
            dopasowania = [
                (dyst, w)
                for w in top_kandydaci
                if (dyst := _odleglosc_damerau_levenshteina(tok, w)) <= max_dystans
            ]

            if dopasowania:
                # Najmniejsza odległość; przy remisie najczęstsze słowo w korpusie
                _, najlepsze = min(
                    dopasowania,
                    key=lambda item: (item[0], -self._licznik_termow[item[1]]),
                )
                poprawione.append(najlepsze)
                zmieniono = True
            else:
                poprawione.append(tok)

        return " ".join(poprawione) if zmieniono else None

    def _parsuj_boolowskie(self, zapytanie: str) -> tuple[list[list[str]], list[str], bool]:
        """Zwraca (klauzule_OR_z_AND, wykluczenia_NOT, czy_uzyto_operatora)."""
        surowe = self._BOOL_OP_RE.split((zapytanie or "").strip())
        if len(surowe) == 1:
            toks = self._tokenizuj(zapytanie)
            return ([toks] if toks else []), [], False

        klauzule: list[list[str]] = [[]]
        wykluczenia: list[str] = []
        tryb = "AND"

        for czesc in surowe:
            if czesc in {"AND", "OR", "NOT"}:
                tryb = czesc
                continue
            toks = self._tokenizuj(czesc)
            if not toks:
                continue
            if tryb == "NOT":
                wykluczenia.extend(toks)
                tryb = "AND"
            elif tryb == "OR":
                klauzule.append(list(toks))
                tryb = "AND"
            else:
                klauzule[-1].extend(toks)

        klauzule = [k for k in klauzule if k]
        return klauzule, wykluczenia, True

    def _pasuje_boolowsko(
        self,
        dok_tokeny: set[str],
        klauzule: list[list[str]],
        wykluczenia: list[str],
    ) -> bool:
        """Sprawdza, czy dokument spełnia warunki AND/OR oraz NOT."""
        if wykluczenia and any(w in dok_tokeny for w in wykluczenia):
            return False
        if not klauzule:
            return True
        return any(all(t in dok_tokeny for t in klauzula) for klauzula in klauzule)

    def szukaj(
        self,
        zapytanie: str,
        model: str = "bm25",
        filtry: dict[str, Any] | None = None,
        top_k: int = TOP_K,
        uzyj_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Główna metoda wyszukiwania z cache LRU + TTL w pamięci i operatorami boolowskimi."""
        wybrany_model = (model or "bm25").strip().lower()
        klucz_filtrow = tuple(
            sorted((k, str(v)) for k, v in (filtry or {}).items() if v is not None and v != "")
        )
        klucz_cache = (zapytanie.strip().lower(), wybrany_model, klucz_filtrow, int(top_k))
        teraz = time.monotonic()

        if uzyj_cache and klucz_cache in self._cache:
            ts, wyniki = self._cache[klucz_cache]
            if teraz - ts <= self._cache_ttl:
                self._cache.move_to_end(klucz_cache)
                self._cache_hits += 1
                return wyniki
            del self._cache[klucz_cache]

        self._cache_misses += 1
        przefiltrowane = self.filtruj_dokumenty(self.dokumenty, filtry=filtry)
        if not przefiltrowane:
            return []

        klauzule, wykluczenia, czy_bool = self._parsuj_boolowskie(zapytanie)
        if czy_bool:
            przefiltrowane = [
                dok
                for dok in przefiltrowane
                if (idx := self._id_to_idx.get(str(dok.get("id")))) is not None
                and self._pasuje_boolowsko(
                    self._korpus_token_sets[idx],
                    klauzule,
                    wykluczenia,
                )
            ]
            if not przefiltrowane:
                return []
            zapytanie_do_rankingu = " ".join(t for k in klauzule for t in k) or zapytanie
        else:
            zapytanie_do_rankingu = zapytanie

        if wybrany_model == "tfidf":
            wyniki = self.rankuj_tfidf(zapytanie_do_rankingu, przefiltrowane, top_k=top_k)
        elif wybrany_model == "bm25":
            wyniki = self.rankuj_bm25(zapytanie_do_rankingu, przefiltrowane, top_k=top_k)
        else:
            raise ValueError(f"Nieznany model rankingowy: '{model}'. Użyj 'tfidf' lub 'bm25'.")

        if uzyj_cache:
            self._cache[klucz_cache] = (teraz, wyniki)
            self._cache.move_to_end(klucz_cache)
            while len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
        return wyniki

    def statystyki_cache(self) -> dict[str, Any]:
        """Zwraca podstawowe statystyki trafień pamięci podręcznej."""
        razem = self._cache_hits + self._cache_misses
        return {
            "rozmiar": len(self._cache),
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "hit_ratio": round(self._cache_hits / razem, 4) if razem else 0.0,
        }