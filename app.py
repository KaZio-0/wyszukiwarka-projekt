from collections import deque
import time
from typing import Any
import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
import numpy as np

from config import TOP_K, BASE_DIR
from search_engine import SearchEngine

app = Flask(__name__)
engine = SearchEngine()
DOSTEPNE_JEZYKI = sorted(
    {str(dok.get("jezyk") or "").strip().lower() for dok in engine.dokumenty if dok.get("jezyk")}
)
DOSTEPNE_ZRODLA = sorted(
    {str(dok.get("zrodlo") or "").strip().lower() for dok in engine.dokumenty if dok.get("zrodlo")}
)
_CZASY_SLA_MS: dict[str, deque[float]] = {
    "tfidf": deque(maxlen=500),
    "bm25": deque(maxlen=500),
}


def _parsuj_int(wartosc: str | None) -> int | None:
    """Bezpiecznie zamienia parametr tekstowy z formularza na int lub None."""
    if wartosc is None:
        return None
    czysty = wartosc.strip()
    if not czysty:
        return None
    try:
        return int(czysty)
    except ValueError:
        return None


def _buduj_filtry(args: Any) -> dict[str, Any]:
    """Zbiera i normalizuje parametry filtrowania z zapytania GET."""
    filtry: dict[str, Any] = {}

    jezyk = (args.get("jezyk") or "").strip().lower()
    zrodlo = (args.get("zrodlo") or "").strip().lower()
    autor = (args.get("autor") or "").strip()
    rok_od = _parsuj_int(args.get("rok_od"))
    rok_do = _parsuj_int(args.get("rok_do"))
    min_popularnosc = _parsuj_int(args.get("min_popularnosc"))

    if jezyk and jezyk != "all":
        filtry["jezyk"] = jezyk
    if zrodlo and zrodlo != "all":
        filtry["zrodlo"] = zrodlo
    if autor:
        filtry["autor"] = autor
    if rok_od is not None:
        filtry["rok_od"] = rok_od
    if rok_do is not None:
        filtry["rok_do"] = rok_do
    if min_popularnosc is not None:
        filtry["min_popularnosc"] = min_popularnosc

    return filtry


@app.route("/api/sla", methods=["GET"])
def api_sla():
    """Zwraca telemetrię opóźnień potoku wyszukiwania (P50 / P95 / P99 w ms)."""
    statystyki: dict[str, Any] = {}
    for nazwa_modelu, probki in _CZASY_SLA_MS.items():
        if not probki:
            statystyki[nazwa_modelu] = {
                "liczba_pomiarow": 0,
                "sredni_czas_ms": None,
                "p50_ms": None,
                "p95_ms": None,
                "p99_ms": None,
            }
            continue
        arr = np.asarray(probki, dtype=float)
        p50, p95, p99 = np.percentile(arr, [50, 95, 99])
        statystyki[nazwa_modelu] = {
            "liczba_pomiarow": len(probki),
            "sredni_czas_ms": round(float(np.mean(arr)), 2),
            "p50_ms": round(float(p50), 2),
            "p95_ms": round(float(p95), 2),
            "p99_ms": round(float(p99), 2),
        }
    return jsonify(statystyki)


@app.route("/", methods=["GET"])
def index():
    """Obsługuje główny widok wyszukiwarki, parametry zapytania, model oraz filtry."""
    zapytanie = (request.args.get("q") or "").strip()
    model = (request.args.get("model") or "bm25").strip().lower()
    if model not in {"tfidf", "bm25"}:
        model = "bm25"

    top_k = _parsuj_int(request.args.get("top_k")) or TOP_K
    top_k = max(1, min(top_k, 100))

    filtry = _buduj_filtry(request.args)
    wyniki: list[dict[str, Any]] = []
    blad: str | None = None
    sugestia: str | None = None
    wyjasnienie_korekty: dict[str, Any] | None = None

    if zapytanie:
        try:
            start = time.perf_counter()
            wyniki = engine.szukaj(
                zapytanie=zapytanie,
                model=model,
                filtry=filtry or None,
                top_k=top_k,
            )
            czas_ms = (time.perf_counter() - start) * 1000.0
            _CZASY_SLA_MS[model].append(czas_ms)

            sugestia = engine.popraw_zapytanie(zapytanie)
            if sugestia and hasattr(engine, "wyjasnij_korekte"):
                for s_in, s_out in zip(zapytanie.split(), sugestia.split()):
                    if s_in.lower() != s_out.lower():
                        wyjasnienie_korekty = engine.wyjasnij_korekte(s_in)
                        break
        except ValueError as exc:
            blad = str(exc)

    return render_template(
        "strona.html",
        zapytanie=zapytanie,
        model=model,
        top_k=top_k,
        filtry=filtry,
        wyniki=wyniki,
        liczba_wynikow=len(wyniki),
        liczba_dokumentow=len(engine.dokumenty),
        dostepne_jezyki=DOSTEPNE_JEZYKI,
        dostepne_zrodla=DOSTEPNE_ZRODLA,
        blad=blad,
        sugestia=sugestia,
        wyjasnienie_korekty=wyjasnienie_korekty,
    )


CHARTS_DIR = Path(BASE_DIR) / "wykresy"


@app.route("/wykresy/<path:filename>", methods=["GET"])
def pobierz_wykres(filename: str):
    """Serwuje wygenerowane pliki PNG z katalogu wykresy/."""
    return send_from_directory(CHARTS_DIR, filename)


KOLEJNOSC_WYKRESOW = [
    "czas_odpowiedzi_modeli.png",
    "porownanie_jakosci_modeli.png",
    "histogram_dlugosci_tekstow.png",
    "rozklad_jezykow_korpusu.png",
    "heatmapa_korelacji_cech.png",
    "rozklad_opoznien_sla.png",
]
@app.route("/wykresy", methods=["GET"])
def strona_wykresy():
    """Wyświetla stronę z wykresami z ewaluacji oraz podstawowymi metrykami."""
    if CHARTS_DIR.exists():
        pozycje = {nazwa: idx for idx, nazwa in enumerate(KOLEJNOSC_WYKRESOW)}
        pliki_wykresow = sorted(
            (p.name for p in CHARTS_DIR.glob("*.png")),
            key=lambda nazwa: (pozycje.get(nazwa, len(KOLEJNOSC_WYKRESOW)), nazwa),
        )
    else:
        pliki_wykresow = []

    raport: dict[str, Any] | None = None
    sciezka_raport = CHARTS_DIR / "raport_ewaluacji.json"
    if sciezka_raport.exists():
        with open(sciezka_raport, "r", encoding="utf-8") as f:
            raport = json.load(f)

    return render_template(
        "wykresy.html",
        wykresy=pliki_wykresow,
        raport=raport,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001)
