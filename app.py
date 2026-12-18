from collections import deque
import time
from typing import Any

from flask import Flask, jsonify, render_template, request
import numpy as np

from config import TOP_K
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
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001)
