import hashlib
import json
import re
import sqlite3
import time
import requests

from config import (
    DB_PATH,
    GUTENDEX_URL,
    LIMIT_REKORDOW,
    OPENLIBRARY_FIELDS,
    OPENLIBRARY_PAUZA_MIEDZY_STRONAMI,
    OPENLIBRARY_QUERY,
    OPENLIBRARY_URL,
)


class BookFetcher:
    """Odpowiada za pobieranie książek z Gutendex, ich normalizację i zapis do bazy."""

    MAX_SUROWYCH_MNOZNIK = 4
    MAX_RETRIES = 7
    PAUZA_MIEDZY_STRONAMI = 0.25

    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "GutendexCollector/2.0"})
        self._znane_hasze: set[str] | None = None

    def _pobierz_json(
            self,
            url: str,
            params: dict | None = None,
            timeout: tuple[int, int] = (5, 25),
    ) -> dict:
        """Pobiera JSON z szybkim odświeżaniem sesji po timeoutach i krótszym backoffem."""
        ostatni_blad: Exception | None = None

        for proba in range(1, self.MAX_RETRIES + 1):
            try:
                resp = self.session.get(url, params=params, timeout=timeout)

                if resp.status_code == 429 or resp.status_code >= 500:
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        opoznienie = min(20.0, float(retry_after))
                    else:
                        opoznienie = min(15.0, 0.5 * (2 ** (proba - 1)))
                    print(
                        f"[gutendex][WARN] HTTP {resp.status_code} dla {url}. "
                        f"Czekam {opoznienie:.1f}s (próba {proba}/{self.MAX_RETRIES})..."
                    )
                    time.sleep(opoznienie)
                    continue

                resp.raise_for_status()
                return resp.json()

            except (requests.RequestException, ValueError) as exc:
                ostatni_blad = exc
                if proba >= 2:
                    self.session.close()
                    self.session = requests.Session()
                    self.session.headers.update({"User-Agent": "GutendexCollector/2.0"})

                opoznienie = min(15.0, 0.5 * (2 ** (proba - 1)))
                print(
                    f"[gutendex][WARN] Błąd połączenia/JSON ({type(exc).__name__}). "
                    f"Czekam {opoznienie:.1f}s (próba {proba}/{self.MAX_RETRIES})..."
                )
                time.sleep(opoznienie)

        raise requests.RequestException(
            f"Nie udało się pobrać {url} po {self.MAX_RETRIES} próbach"
        ) from ostatni_blad

    @staticmethod
    def _wyczysc_tekst(wartosc) -> str:
        """Usuwa znaczniki HTML i nadmiarowe białe znaki."""
        if not wartosc:
            return ""
        if isinstance(wartosc, list):
            wartosc = " ".join(str(x) for x in wartosc if x)
        czysty = re.sub(r"<[^>]+>", " ", str(wartosc))
        return re.sub(r"\s+", " ", czysty).strip()

    @staticmethod
    def _normalizuj_rok(wartosc) -> int | None:
        """Wyciąga rok publikacji jako liczbę całkowitą."""
        if wartosc is None:
            return None
        if isinstance(wartosc, int):
            return wartosc if 1000 <= wartosc <= 2026 else None
        match = re.search(r"\b(1[0-9]{3}|20[0-2][0-9])\b", str(wartosc))
        return int(match.group(1)) if match else None

    @staticmethod
    def _normalizuj_jezyk(jezyk) -> str:
        """Ujednolica kod języka (np. 'eng' -> 'en')."""
        if isinstance(jezyk, list):
            jezyk = jezyk[0] if jezyk else "unknown"
        kod = str(jezyk or "unknown").strip().lower()
        mapa = {
            "eng": "en",
            "english": "en",
            "pol": "pl",
            "polish": "pl",
            "deu": "de",
            "ger": "de",
            "fra": "fr",
            "fre": "fr",
            "spa": "es",
        }
        return mapa.get(kod, kod[:10] if kod else "unknown")

    @staticmethod
    def _wyciagnij_rok_published_in(summaries) -> int | None:
        """Szuka w `summaries` frazy 'published in YYYY' i zwraca rok jako int."""
        if not summaries:
            return None
        tekst = (
            " ".join(str(s) for s in summaries if s)
            if isinstance(summaries, list)
            else str(summaries)
        )
        match = re.search(
            r"\bpublished\s+in\s+(1[0-9]{3}|20[0-2][0-9])\b",
            tekst,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        rok = int(match.group(1))
        return rok if 1000 <= rok <= 2026 else None

    @staticmethod
    def _tytul_czytelny(tytul: str) -> bool:
        """Sprawdza, czy tytuł jest niepusty i wolny od typowych błędów kodowania."""
        if not tytul or len(tytul.strip()) < 2:
            return False
        if re.search(r"(?:Ãƒ|Ã‚|Å‚|Å›|Ä™|â€™|â€œ|â€|ï¿½|\ufffd)", tytul):
            return False
        return True

    def polacz_z_baza(self) -> sqlite3.Connection:
        """Nawiązuje połączenie z bazą SQLite, włącza WAL i tworzy tabele oraz indeksy."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA synchronous=NORMAL;")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ksiazki (
                id TEXT PRIMARY KEY,
                zrodlo TEXT NOT NULL,
                tytul TEXT NOT NULL,
                opis TEXT,
                autorzy TEXT,
                rok INTEGER,
                jezyk TEXT,
                tematy TEXT,
                popularnosc INTEGER DEFAULT 0,
                liczba_autorow INTEGER DEFAULT 0,
                liczba_tematow INTEGER DEFAULT 0,
                dlugosc_tekstu INTEGER DEFAULT 0,
                hash_tresci TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS stan_pobierania (
                klucz TEXT PRIMARY KEY,
                wartosc TEXT
            )
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_ksiazki_zrodlo ON ksiazki(zrodlo)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_ksiazki_rok ON ksiazki(rok)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_ksiazki_jezyk ON ksiazki(jezyk)")
        cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_ksiazki_hash_uniq ON ksiazki(hash_tresci)")

        conn.commit()
        return conn

    def _pobierz_stan(self, conn: sqlite3.Connection, klucz: str) -> str | None:
        row = conn.execute(
            "SELECT wartosc FROM stan_pobierania WHERE klucz = ?", (klucz,)
        ).fetchone()
        return row[0] if row else None

    def _zapisz_stan(self, conn: sqlite3.Connection, klucz: str, wartosc: str) -> None:
        conn.execute(
            "INSERT INTO stan_pobierania (klucz, wartosc) VALUES (?, ?) "
            "ON CONFLICT(klucz) DO UPDATE SET wartosc = excluded.wartosc",
            (klucz, wartosc),
        )

    def _zaladuj_znane_hasze(self, conn: sqlite3.Connection) -> set[str]:
        """Ładuje istniejące hasze z bazy tylko raz na sesję."""
        if self._znane_hasze is None:
            self._znane_hasze = {
                row[0]
                for row in conn.execute(
                    "SELECT hash_tresci FROM ksiazki WHERE hash_tresci IS NOT NULL"
                )
            }
        return self._znane_hasze

    def pobierz_z_gutendex(
        self,
        limit: int,
        conn: sqlite3.Connection | None = None,
        od_nowa: bool = False,
    ) -> tuple[int, int]:
        """Pobiera strony z Gutendex z możliwością wznowienia i zapisuje na bieżąco do bazy.

        Zwraca krotkę: (liczba_surowych, liczba_dodanych_unikatowych).
        """
        surowe_licznik = 0
        znormalizowane_paczka: list[dict] = []
        dodano_razem = 0

        zapisany_url = None
        if conn is not None and not od_nowa:
            zapisany_url = self._pobierz_stan(conn, "gutendex_next_url")

        url: str | None = zapisany_url if zapisany_url else GUTENDEX_URL
        params: dict | None = None if zapisany_url else {"page": 1}

        w_bazie_start = (
            conn.execute("SELECT COUNT(*) FROM ksiazki WHERE zrodlo = 'gutendex'").fetchone()[0]
            if conn is not None
            else 0
        )
        w_bazie_aktualnie = w_bazie_start
        max_surowych = max(limit, limit * self.MAX_SUROWYCH_MNOZNIK)
        strona = 1

        if zapisany_url:
            print(f"[gutendex] Wznawianie od zapisanego URL: {zapisany_url} (w bazie: {w_bazie_aktualnie})")

        while w_bazie_aktualnie < limit and surowe_licznik < max_surowych and url:
            t0 = time.perf_counter()
            payload = self._pobierz_json(url, params=params, timeout=(5, 25))
            dt = time.perf_counter() - t0
            params = None

            results = payload.get("results", [])
            if not results:
                break

            for item in results:
                if not isinstance(item, dict):
                    continue
                surowe_licznik += 1
                rek = self.normalizuj_rekord(item, "gutendex")
                if rek is not None:
                    znormalizowane_paczka.append(rek)
                if surowe_licznik >= max_surowych:
                    break

            next_url = payload.get("next") or ""

            if conn is not None:
                nowe = self.zapisz_dokumenty(conn, znormalizowane_paczka, commit=False)
                znormalizowane_paczka.clear()
                dodano_razem += nowe
                w_bazie_aktualnie += nowe

                # Zapisujemy postęp strony w tej samej transakcji co nowe rekordy
                self._zapisz_stan(conn, "gutendex_next_url", next_url)
                conn.commit()
            else:
                dodano_razem += len(znormalizowane_paczka)
                w_bazie_aktualnie += len(znormalizowane_paczka)
                znormalizowane_paczka.clear()

            print(
                f"[gutendex] strona {strona} ({dt:.2f}s) | "
                f"surowych: {surowe_licznik}, w bazie: {w_bazie_aktualnie}/{limit} "
                f"(+{dodano_razem} w tej sesji)"
            )

            strona += 1
            url = next_url or None
            if url and w_bazie_aktualnie < limit:
                time.sleep(self.PAUZA_MIEDZY_STRONAMI)

        return surowe_licznik, dodano_razem

    def pobierz_z_openlibrary(
            self,
            limit: int,
            conn: sqlite3.Connection | None = None,
            zapytanie: str = OPENLIBRARY_QUERY,
            od_nowa: bool = False,
    ) -> tuple[int, int]:
        """Pobiera książki z Open Library Search API z bezpiecznym limitem tempa."""
        surowe_licznik = 0
        znormalizowane_paczka: list[dict] = []
        dodano_razem = 0

        zapisana_strona = 1
        if conn is not None and not od_nowa:
            raw_page = self._pobierz_stan(conn, "openlibrary_next_page")
            if raw_page and raw_page.isdigit():
                zapisana_strona = max(1, int(raw_page))

        w_bazie_start = (
            conn.execute("SELECT COUNT(*) FROM ksiazki WHERE zrodlo = 'openlibrary'").fetchone()[0]
            if conn is not None
            else 0
        )
        w_bazie_aktualnie = w_bazie_start
        max_surowych = max(limit, limit * self.MAX_SUROWYCH_MNOZNIK)
        strona = zapisana_strona
        page_size = 50

        if zapisana_strona > 1:
            print(f"[openlibrary] Wznawianie od strony {strona} (w bazie: {w_bazie_aktualnie})")

        while w_bazie_aktualnie < limit and surowe_licznik < max_surowych:
            params = {
                "q": zapytanie,
                "page": strona,
                "limit": page_size,
                "fields": OPENLIBRARY_FIELDS,
            }
            t0 = time.perf_counter()
            payload = self._pobierz_json(OPENLIBRARY_URL, params=params, timeout=(5, 25))
            dt = time.perf_counter() - t0

            docs = payload.get("docs") or []
            if not docs:
                break

            for item in docs:
                if not isinstance(item, dict):
                    continue
                surowe_licznik += 1
                rek = self.normalizuj_rekord(item, "openlibrary")
                if rek is not None:
                    znormalizowane_paczka.append(rek)
                if surowe_licznik >= max_surowych:
                    break

            if conn is not None:
                nowe = self.zapisz_dokumenty(conn, znormalizowane_paczka, commit=False)
                znormalizowane_paczka.clear()
                dodano_razem += nowe
                w_bazie_aktualnie += nowe
                self._zapisz_stan(conn, "openlibrary_next_page", str(strona + 1))
                conn.commit()
            else:
                dodano_razem += len(znormalizowane_paczka)
                w_bazie_aktualnie += len(znormalizowane_paczka)
                znormalizowane_paczka.clear()

            print(
                f"[openlibrary] strona {strona} ({dt:.2f}s) | "
                f"surowych: {surowe_licznik}, w bazie: {w_bazie_aktualnie}/{limit} "
                f"(+{dodano_razem} w tej sesji)"
            )

            strona += 1
            if w_bazie_aktualnie < limit:
                time.sleep(OPENLIBRARY_PAUZA_MIEDZY_STRONAMI)

        return surowe_licznik, dodano_razem

    def normalizuj_rekord(self, surowy_rekord: dict, zrodlo: str = "gutendex") -> dict | None:
        """Przekształca rekord z Gutendex na wspólny schemat cech książki."""
        if not isinstance(surowy_rekord, dict):
            return None

        if zrodlo == "openlibrary":
            raw_key = str(surowy_rekord.get("key") or "").strip()
            clean_key = raw_key.strip("/").split("/")[-1] if raw_key else ""
            rekord_id = f"openlibrary:{clean_key}" if clean_key else ""

            tytul_glowny = self._wyczysc_tekst(surowy_rekord.get("title"))
            podtytul = self._wyczysc_tekst(surowy_rekord.get("subtitle"))
            tytul = f"{tytul_glowny}: {podtytul}" if (tytul_glowny and podtytul) else tytul_glowny

            autorzy = [
                self._wyczysc_tekst(a)
                for a in (surowy_rekord.get("author_name") or [])
                if self._wyczysc_tekst(a)
            ]
            tematy = [
                self._wyczysc_tekst(t)
                for t in (surowy_rekord.get("subject") or [])
                if self._wyczysc_tekst(t)
            ]

            liczba_stron = surowy_rekord.get("number_of_pages_median")
            dodatek_stron = (
                f"Liczba stron: {int(liczba_stron)}"
                if isinstance(liczba_stron, (int, float)) and liczba_stron > 0
                else ""
            )
            baza_opisu = ", ".join(tematy[:6]) if tematy else tytul
            opis = f"{baza_opisu} ({dodatek_stron})" if (baza_opisu and dodatek_stron) else baza_opisu

            rok = self._normalizuj_rok(surowy_rekord.get("first_publish_year"))
            langs = surowy_rekord.get("language") or ["unknown"]
            jezyk = self._normalizuj_jezyk(langs[0] if isinstance(langs, list) and langs else langs)
            popularnosc = surowy_rekord.get("edition_count") or 0

            if not rekord_id or not autorzy or not opis or not self._tytul_czytelny(tytul):
                return None

            unikalne_tematy: list[str] = []
            for t in tematy:
                if t not in unikalne_tematy:
                    unikalne_tematy.append(t)
                if len(unikalne_tematy) >= 10:
                    break

            try:
                pop_int = max(0, int(popularnosc))
            except (TypeError, ValueError):
                pop_int = 0

            rekord = {
                "id": rekord_id,
                "zrodlo": "openlibrary",
                "tytul": tytul,
                "opis": opis,
                "autorzy": json.dumps(autorzy, ensure_ascii=False),
                "rok": rok,
                "jezyk": jezyk,
                "tematy": json.dumps(unikalne_tematy, ensure_ascii=False),
                "popularnosc": pop_int,
                "liczba_autorow": len(autorzy),
                "liczba_tematow": len(unikalne_tematy),
                "dlugosc_tekstu": len(f"{tytul} {opis}".strip()),
                "hash_tresci": "",
            }
            rekord["hash_tresci"] = self.oblicz_hash_dokumentu(rekord)
            return rekord

        if zrodlo != "gutendex":
            return None

        gid = surowy_rekord.get("id")
        rekord_id = f"gutendex:{gid}" if gid is not None else ""
        tytul = self._wyczysc_tekst(surowy_rekord.get("title"))
        autorzy = [
            self._wyczysc_tekst(a.get("name"))
            for a in (surowy_rekord.get("authors") or [])
            if isinstance(a, dict) and self._wyczysc_tekst(a.get("name"))
        ]
        subjects = surowy_rekord.get("subjects") or []
        bookshelves = surowy_rekord.get("bookshelves") or []
        tematy = [
            self._wyczysc_tekst(t)
            for t in (list(subjects) + list(bookshelves))
            if self._wyczysc_tekst(t)
        ]
        summaries = surowy_rekord.get("summaries") or []
        opis_summary = self._wyczysc_tekst(summaries)
        opis = opis_summary if opis_summary else ", ".join(tematy[:5])
        rok = self._wyciagnij_rok_published_in(summaries)
        langs = surowy_rekord.get("languages") or ["unknown"]
        jezyk = self._normalizuj_jezyk(langs[0] if langs else "unknown")
        popularnosc = surowy_rekord.get("download_count") or 0

        if not rekord_id or not autorzy or not opis or not self._tytul_czytelny(tytul):
            return None

        unikalne_tematy: list[str] = []
        for t in tematy:
            if t not in unikalne_tematy:
                unikalne_tematy.append(t)
            if len(unikalne_tematy) >= 10:
                break

        try:
            pop_int = max(0, int(popularnosc))
        except (TypeError, ValueError):
            pop_int = 0

        liczba_autorow = len(autorzy)
        liczba_tematow = len(unikalne_tematy)
        dlugosc_tekstu = len(f"{tytul} {opis}".strip())

        rekord = {
            "id": rekord_id,
            "zrodlo": "gutendex",
            "tytul": tytul,
            "opis": opis,
            "autorzy": json.dumps(autorzy, ensure_ascii=False),
            "rok": rok,
            "jezyk": jezyk,
            "tematy": json.dumps(unikalne_tematy, ensure_ascii=False),
            "popularnosc": pop_int,
            "liczba_autorow": liczba_autorow,
            "liczba_tematow": liczba_tematow,
            "dlugosc_tekstu": dlugosc_tekstu,
            "hash_tresci": "",
        }
        rekord["hash_tresci"] = self.oblicz_hash_dokumentu(rekord)
        return rekord

    def oblicz_hash_dokumentu(self, rekord: dict) -> str:
        """Wyznacza skrót (hash) dokumentu na potrzeby wykrywania duplikatów."""
        tytul = str(rekord.get("tytul") or "").lower().strip()
        try:
            autorzy = json.loads(rekord.get("autorzy") or "[]")
        except (TypeError, json.JSONDecodeError):
            autorzy = []
        glowni_autorzy = "|".join(str(a).lower().strip() for a in autorzy[:2])
        klucz = f"{tytul}|{glowni_autorzy}"
        return hashlib.sha256(klucz.encode("utf-8")).hexdigest()

    def zapisz_dokumenty(
        self,
        conn: sqlite3.Connection,
        dokumenty: list[dict],
        commit: bool = True,
    ) -> int:
        """Zapisuje unikatowe dokumenty do bazy SQLite i zwraca liczbę nowych rekordów."""
        if not dokumenty:
            return 0

        istniejace_hasze = self._zaladuj_znane_hasze(conn)

        do_zapisu: list[dict] = []
        for dok in dokumenty:
            h = dok.get("hash_tresci")
            if h and h in istniejace_hasze:
                continue
            if h:
                istniejace_hasze.add(h)
            do_zapisu.append(dok)

        if not do_zapisu:
            return 0

        sql = """
            INSERT OR IGNORE INTO ksiazki (
                id, zrodlo, tytul, opis, autorzy, rok, jezyk,
                tematy, popularnosc, liczba_autorow, liczba_tematow,
                dlugosc_tekstu, hash_tresci
            ) VALUES (
                :id, :zrodlo, :tytul, :opis, :autorzy, :rok, :jezyk,
                :tematy, :popularnosc, :liczba_autorow, :liczba_tematow,
                :dlugosc_tekstu, :hash_tresci
            )
        """
        przed = conn.total_changes
        conn.executemany(sql, do_zapisu)
        if commit:
            conn.commit()
        return conn.total_changes - int(przed)

    def uruchom(self, limit: int = LIMIT_REKORDOW) -> None:
        """Pobiera i zapisuje książki z wybranych źródeł do limitu."""
        pobierz_gutendex = False
        pobierz_openlibrary = True

        conn = self.polacz_z_baza()
        try:
            try:
                if pobierz_gutendex:
                    surowe_g, dodano_g = self.pobierz_z_gutendex(limit, conn=conn)
                    print(
                        f"[gutendex] koniec | pobrano surowych: {surowe_g}, "
                        f"dodano unikatowych w sesji: {dodano_g}"
                    )

                if pobierz_openlibrary:
                    surowe_ol, dodano_ol = self.pobierz_z_openlibrary(limit, conn=conn)
                    print(
                        f"[openlibrary] koniec | pobrano surowych: {surowe_ol}, "
                        f"dodano unikatowych w sesji: {dodano_ol}"
                    )
            except KeyboardInterrupt:
                conn.commit()
                print(
                    "\n[pobieranie] Przerwano ręcznie (Ctrl+C). Stan zapisany — kolejne uruchomienie wznowi pobieranie.")
            except requests.RequestException as exc:
                conn.commit()
                print(f"[pobieranie] Przerwano po błędzie połączenia: {exc}. Kolejne uruchomienie wznowi pobieranie.")

            razem = conn.execute("SELECT COUNT(*) FROM ksiazki").fetchone()[0]
            print(f"Łącznie rekordów w '{self.db_path}': {razem}")
        finally:
            self.session.close()
            conn.close()


if __name__ == "__main__":
    # Możesz ustawić LIMIT_REKORDOW = 25000 w config.py albo przekazać wprost:
    BookFetcher().uruchom(limit=25_000)