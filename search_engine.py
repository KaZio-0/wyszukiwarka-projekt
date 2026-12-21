import html
import json
import pickle
import re
import sqlite3
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import BASE_DIR, DB_PATH, TOP_K

try:
    import spacy
except ImportError:  # pragma: no cover
    spacy = None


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
    _SPACY_MODEL = "en_core_web_sm"
    _MAX_TEKST_DO_LEMATYZACJI = 2000

    def __init__(self, db_path: str = DB_PATH, token_cache_path: Path | None = None) -> None:
        """Inicjalizuje silnik, przyrostowy cache tokenów na dysku oraz indeksy."""
        self.db_path = db_path
        self._token_cache_path = token_cache_path or (Path(BASE_DIR) / ".cache_tokeny_spacy.pkl")
        self._nlp = self._zaladuj_spacy()
        self.dokumenty: list[dict[str, Any]] = self.wczytaj_dokumenty()
        self._id_to_idx: dict[str, int] = {
            str(dok.get("id")): idx for idx, dok in enumerate(self.dokumenty)
        }

        # Przyrostowy cache per dokument: tylko nowe/zmienione rekordy idą przez spaCy
        korpus_tokeny = self._pobierz_tokeny_korpus_z_cache(self.dokumenty)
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
    def _zaladuj_spacy(cls) -> Any | None:
        """Ładuje lekki model spaCy bez parsera i NER; zwraca None przy braku modelu."""
        if spacy is None:
            return None
        try:
            return spacy.load(cls._SPACY_MODEL, disable=["parser", "ner"])
        except OSError:
            return None

    def _podpis_modelu(self) -> str:
        """Zwraca identyfikator bieżącego trybu tokenizacji dla unieważniania cache'a."""
        return f"spacy:{self._SPACY_MODEL}" if self._nlp is not None else "regex_fallback"

    def _wczytaj_cache_tokenow(self) -> dict[str, tuple[str, str, list[str]]]:
        """Wczytuje cache {doc_id: (hash_tresci, podpis_modelu, tokeny)} z dysku."""
        if not self._token_cache_path.exists():
            return {}
        try:
            with open(self._token_cache_path, "rb") as f:
                dane = pickle.load(f)
            return dane if isinstance(dane, dict) else {}
        except (OSError, pickle.PickleError, EOFError):
            return {}

    def _zapisz_cache_tokenow(self, cache: dict[str, tuple[str, str, list[str]]]) -> None:
        """Zapisuje cache tokenów atomowo, aby uniknąć uszkodzenia przy przerwaniu."""
        try:
            self._token_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._token_cache_path.with_suffix(".tmp")
            with open(tmp_path, "wb") as f:
                pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp_path.replace(self._token_cache_path)
        except OSError:
            pass

    def _pobierz_tokeny_korpus_z_cache(self, dokumenty: list[dict[str, Any]]) -> list[list[str]]:
        """Zwraca tokeny dla całego korpusu, przeliczając tylko nowe lub zmienione rekordy."""
        if not dokumenty:
            return []

        podpis = self._podpis_modelu()
        cache_dysku = self._wczytaj_cache_tokenow()
        nowy_cache: dict[str, tuple[str, str, list[str]]] = {}
        wyniki: list[list[str] | None] = [None] * len(dokumenty)
        do_przeliczenia: list[tuple[int, str, str, str]] = []

        for idx, dok in enumerate(dokumenty):
            doc_id = str(dok.get("id") or idx)
            tekst = str(dok.get("_tekst") or "")[: self._MAX_TEKST_DO_LEMATYZACJI]
            h = str(dok.get("hash_tresci") or "") or tekst

            wpis = cache_dysku.get(doc_id)
            if wpis is not None and wpis[0] == h and wpis[1] == podpis:
                wyniki[idx] = wpis[2]
                nowy_cache[doc_id] = wpis
            else:
                do_przeliczenia.append((idx, doc_id, h, tekst))

        if do_przeliczenia:
            teksty_do_nlp = [item[3] for item in do_przeliczenia]
            przeliczone = self._tokenizuj_korpus(teksty_do_nlp)
            for (idx, doc_id, h, _), tokeny in zip(do_przeliczenia, przeliczone):
                wyniki[idx] = tokeny
                nowy_cache[doc_id] = (h, podpis, tokeny)

        # Zapisuj na dysk, gdy pojawiły się zmiany lub usunięto rekordy z bazy
        if do_przeliczenia or len(nowy_cache) != len(cache_dysku):
            self._zapisz_cache_tokenow(nowy_cache)

        return [toks if toks is not None else [] for toks in wyniki]

    def _doc_na_tokeny(self, doc: Any) -> list[str]:
        """Zamienia przetworzony obiekt spaCy Doc na listę znormalizowanych lematów."""
        tokeny: list[str] = []
        for tok in doc:
            if tok.is_space or tok.is_punct:
                continue
            lemma = (tok.lemma_ or tok.text).strip().lower()
            if lemma == "-pron-":
                lemma = tok.text.lower()
            if self._TOKEN_RE.fullmatch(lemma):
                tokeny.append(lemma)
        return tokeny

    def _tokenizuj_korpus(self, teksty: list[str]) -> list[list[str]]:
        """Tokenizuje i lematyzuje listę tekstów wsadowo (lub awaryjnie regexem)."""
        if not teksty:
            return []
        if self._nlp is None:
            return [self._tokenizuj_regex(t) for t in teksty]
        return [
            self._doc_na_tokeny(doc)
            for doc in self._nlp.pipe(teksty, batch_size=512)
        ]

    @classmethod
    def _tokenizuj_regex(cls, tekst: str) -> list[str]:
        """Awaryjna tokenizacja bez modelu językowego."""
        if not tekst:
            return []
        return [t.lower() for t in cls._TOKEN_RE.findall(tekst)]

    def _tokenizuj(self, tekst: str) -> list[str]:
        """Dzieli tekst na tokeny i zwraca ich lematy (spaCy) lub tokeny małe (fallback)."""
        if not tekst:
            return []
        przyciete = tekst[: self._MAX_TEKST_DO_LEMATYZACJI]
        if self._nlp is None:
            return self._tokenizuj_regex(przyciete)
        return self._doc_na_tokeny(self._nlp(przyciete))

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
                part for part in (tytul, autorzy_str, tematy_str, opis) if part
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
            if not tok.isalpha() or len(tok) < 3 or self._licznik_termow.get(tok, 0) >= 5:
                poprawione.append(tok)
                continue

            max_dystans = 1 if len(tok) <= 4 else 2
            prog_jaccard = 0.1 if len(tok) <= 5 else 0.2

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

            if not top_kandydaci and len(tok) <= 5:
                top_kandydaci = [
                    w for w in self._slownik_termow if abs(len(w) - len(tok)) <= max_dystans
                ]

            dopasowania = [
                (dyst, w)
                for w in top_kandydaci
                if (dyst := _odleglosc_damerau_levenshteina(tok, w)) <= max_dystans
            ]

            if dopasowania:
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

    def wyjasnij_korekte(self, slowo: str, limit_kandydatow: int = 5) -> dict[str, Any] | None:
        """Zwraca szczegóły doboru sugestii (2-gramy, Jaccard, Damerau-Levenshtein, częstość)."""
        slowo_norm = slowo.lower().strip()
        if not slowo_norm.isalpha() or len(slowo_norm) < 3 or self._licznik_termow.get(slowo_norm, 0) >= 5:
            return None

        max_dystans = 1 if len(slowo_norm) <= 4 else 2
        prog_jaccard = 0.1 if len(slowo_norm) <= 5 else 0.2
        szukane_bg = set(_k_gramy(slowo_norm, k=2))

        kandydaci_zbior: set[str] = set()
        for gram in szukane_bg:
            kandydaci_zbior.update(self._indeks_2gramow.get(gram, ()))

        ocenieni = [
            (j, w)
            for w in kandydaci_zbior
            if abs(len(w) - len(slowo_norm)) <= max_dystans
            and (j := _podobienstwo_jaccarda(slowo_norm, w, k=2)) >= prog_jaccard
        ]
        ocenieni.sort(key=lambda item: (-item[0], -self._licznik_termow[item[1]]))
        top_kandydaci = [w for _, w in ocenieni[:500]]

        if not top_kandydaci and len(slowo_norm) <= 5:
            top_kandydaci = [
                w for w in self._slownik_termow if abs(len(w) - len(slowo_norm)) <= max_dystans
            ]

        wyniki = []
        for kandydat in top_kandydaci:
            dystans = _odleglosc_damerau_levenshteina(slowo_norm, kandydat)
            if dystans > max_dystans:
                continue
            kand_bg = set(_k_gramy(kandydat, k=2))
            wspolne = szukane_bg & kand_bg
            jaccard = _podobienstwo_jaccarda(slowo_norm, kandydat, k=2)
            czestosc = self._licznik_termow.get(kandydat, 0)
            wyniki.append({
                "slowo": kandydat,
                "bigramy": sorted(kand_bg),
                "wspolne": sorted(wspolne),
                "jaccard": round(jaccard, 2),
                "dystans": dystans,
                "czestosc": czestosc,
            })

        if not wyniki:
            return None

        wyniki.sort(key=lambda x: (x["dystans"], -x["czestosc"], -x["jaccard"]))
        return {
            "wejscie": slowo_norm,
            "bigramy_wejscia": sorted(szukane_bg),
            "kandydaci": wyniki[:limit_kandydatow],
        }
