# Przechowuje stale konfigurację projektu (ścieżki, adresy API, limity).
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "baza.db")

# Adresy API dla 3 zrodel ksiazkowych
GUTENDEX_URL = "https://gutendex.com/books"
OPENLIBRARY_URL = "https://openlibrary.org/search.json"
ARCHIVE_URL = "https://archive.org/advancedsearch.php"

# Na start testujemy na 200 rekordach (lacznie z 3 zrodel);
# docelowo mozna zwiekszyc np. na 25000+ lub 50000+
LIMIT_REKORDOW = 300
PER_PAGE = 50
TOP_K = 10

# Domyslne zapytania do katalogow ksiazkowych
OPENLIBRARY_QUERY = "history"
ARCHIVE_QUERY = "mediatype:texts AND language:(eng OR pol)"

OPENLIBRARY_FIELDS = (
    "key,title,subtitle,author_name,first_publish_year,"
    "language,subject,edition_count,number_of_pages_median"
)
OPENLIBRARY_PAUZA_MIEDZY_STRONAMI = 1.5