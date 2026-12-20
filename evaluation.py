import csv
import html
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import BASE_DIR, TOP_K
from search_engine import SearchEngine

CHARTS_DIR = Path(BASE_DIR) / "wykresy"
QRELS_TEMPLATE_PATH = Path(BASE_DIR) / "qrels_do_oceny.csv"
QRELS_PATH = Path(BASE_DIR) / "qrels.csv"
PROG_RELEWANCJI = 2.0  # skala 0-3: >= 2 traktowane jako relewantne w miarach binarnych

ZAPYTANIA_SZABLONY: list[dict[str, Any]] = [
    {"id": "q01", "zapytanie": "history europe war", "slowa_kluczowe": ["history", "europe", "war"], "filtry": None},
    {"id": "q02", "zapytanie": "science astronomy physics", "slowa_kluczowe": ["science", "astronomy", "physics", "nature"], "filtry": None},
    {"id": "q03", "zapytanie": "philosophy ethics mind", "slowa_kluczowe": ["philosophy", "ethics", "mind", "reason"], "filtry": None},
    {"id": "q04", "zapytanie": "poetry love sonnets", "slowa_kluczowe": ["poetry", "poem", "poems", "sonnets", "love"], "filtry": None},
    {"id": "q05", "zapytanie": "adventure sea voyage", "slowa_kluczowe": ["sea", "voyage", "ship", "island", "adventure"], "filtry": None},
    {"id": "q06", "zapytanie": "french literature novel", "slowa_kluczowe": ["french", "novel", "paris", "france"], "filtry": {"jezyk": "en"}},
    {"id": "q07", "zapytanie": "music opera symphony", "slowa_kluczowe": ["music", "opera", "symphony", "song"], "filtry": None},
    {"id": "q08", "zapytanie": "greek mythology gods heroes", "slowa_kluczowe": ["greek", "mythology", "myth", "gods", "hero"], "filtry": None},
]


def _wyczysc_fragment(tekst: str) -> str:
    """Usuwa tagi HTML z fragmentu przed zapisem do pliku CSV."""
    bez_tagow = re.sub(r"<[^>]+>", "", tekst or "")
    return html.unescape(bez_tagow).strip()


def wczytaj_zapytania_testowe(
    engine: SearchEngine | None = None,
) -> list[dict[str, Any]]:
    """Zwraca zestaw zapytań testowych z heurystycznym zbiorem referencyjnym (fallback)."""
    zapytania: list[dict[str, Any]] = []
    dokumenty = engine.dokumenty if engine is not None else []

    for pozycja in ZAPYTANIA_SZABLONY:
        oczekiwane_ids: list[str] = []
        if dokumenty:
            klucze = [k.lower() for k in pozycja["slowa_kluczowe"]]
            for dok in dokumenty:
                pole_tekstowe = " ".join(
                    str(dok.get(p) or "")
                    for p in ("tytul", "opis", "tematy_str", "autorzy_str")
                ).lower()
                if any(k in pole_tekstowe for k in klucze):
                    dok_id = str(dok.get("id") or "")
                    if dok_id:
                        oczekiwane_ids.append(dok_id)

        zapytania.append(
            {
                "id": pozycja["id"],
                "zapytanie": pozycja["zapytanie"],
                "filtry": pozycja["filtry"],
                "oczekiwane": oczekiwane_ids,
                "qrels": None,
            }
        )

    return zapytania


def eksportuj_szablon_qrels(
    engine: SearchEngine,
    sciezka: Path = QRELS_TEMPLATE_PATH,
    top_k: int = TOP_K,
) -> Path:
    """Tworzy plik CSV do ślepej oceny ręcznej (pooling Top-K z TF-IDF i BM25)."""
    wiersze: list[dict[str, Any]] = []

    for item in ZAPYTANIA_SZABLONY:
        pula: dict[str, dict[str, Any]] = {}
        for model in ("tfidf", "bm25"):
            wyniki = engine.szukaj(
                zapytanie=item["zapytanie"],
                model=model,
                filtry=item["filtry"],
                top_k=top_k,
                uzyj_cache=False,
            )
            for dok in wyniki:
                dok_id = str(dok.get("id") or "")
                if dok_id and dok_id not in pula:
                    pula[dok_id] = dok

        # Sortowanie po ID ukrywa ranking i nazwę modelu przed oceniającymi
        for dok_id in sorted(pula):
            dok = pula[dok_id]
            wiersze.append(
                {
                    "zapytanie_id": item["id"],
                    "zapytanie": item["zapytanie"],
                    "filtry_json": json.dumps(item["filtry"], ensure_ascii=False) if item["filtry"] else "",
                    "doc_id": dok_id,
                    "tytul": dok.get("tytul") or "",
                    "autorzy": dok.get("autorzy_str") or "",
                    "jezyk": dok.get("jezyk") or "",
                    "rok": dok.get("rok") if dok.get("rok") is not None else "",
                    "fragment": _wyczysc_fragment(str(dok.get("fragment") or "")),
                    "ocena_osoba1": "",
                    "ocena_osoba2": "",
                }
            )

    pola = [
        "zapytanie_id",
        "zapytanie",
        "filtry_json",
        "doc_id",
        "tytul",
        "autorzy",
        "jezyk",
        "rok",
        "fragment",
        "ocena_osoba1",
        "ocena_osoba2",
    ]
    with open(sciezka, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pola, delimiter=";")
        writer.writeheader()
        writer.writerows(wiersze)

    print(f"Wygenerowano szablon qrels ({len(wiersze)} par) -> {sciezka}")
    return sciezka


def oblicz_kappa_cohena(oceny_1: list[int], oceny_2: list[int]) -> float | None:
    """Oblicza wieloklasowy współczynnik zgodności sędziów kappa Cohena (skala 0-3)."""
    if not oceny_1 or len(oceny_1) != len(oceny_2):
        return None

    n = len(oceny_1)
    zgodne = sum(1 for a, b in zip(oceny_1, oceny_2) if a == b)
    p_o = zgodne / n

    kategorie = (0, 1, 2, 3)
    p_e = sum(
        (oceny_1.count(k) / n) * (oceny_2.count(k) / n)
        for k in kategorie
    )

    mianownik = 1.0 - p_e
    if mianownik == 0.0:
        return 1.0 if p_o == 1.0 else 0.0
    return round((p_o - p_e) / mianownik, 4)


def wczytaj_qrels(
    sciezka: Path = QRELS_PATH,
    prog_relewancji: float = PROG_RELEWANCJI,
) -> tuple[list[dict[str, Any]], float | None] | None:
    """Wczytuje ręcznie oceniony plik qrels.csv (0-3) i liczy współczynnik kappa Cohena."""
    if not sciezka.exists():
        return None

    oceny_1: list[int] = []
    oceny_2: list[int] = []
    grupy: dict[str, dict[str, Any]] = {}

    with open(sciezka, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            surowa_1 = (row.get("ocena_osoba1") or "").strip()
            surowa_2 = (row.get("ocena_osoba2") or "").strip()
            if not surowa_1 or not surowa_2:
                continue
            try:
                o1 = int(surowa_1)
                o2 = int(surowa_2)
            except ValueError:
                continue
            if o1 not in (0, 1, 2, 3) or o2 not in (0, 1, 2, 3):
                continue

            q_id = (row.get("zapytanie_id") or "").strip()
            doc_id = (row.get("doc_id") or "").strip()
            if not q_id or not doc_id:
                continue

            oceny_1.append(o1)
            oceny_2.append(o2)

            if q_id not in grupy:
                filtry_raw = (row.get("filtry_json") or "").strip()
                grupy[q_id] = {
                    "id": q_id,
                    "zapytanie": (row.get("zapytanie") or "").strip(),
                    "filtry": json.loads(filtry_raw) if filtry_raw else None,
                    "qrels": {},
                }
            grupy[q_id]["qrels"][doc_id] = (o1 + o2) / 2.0

    if not grupy:
        return None

    zapytania: list[dict[str, Any]] = []
    for q_id in sorted(grupy):
        item = grupy[q_id]
        oczekiwane = [
            doc_id for doc_id, ocena in item["qrels"].items() if ocena >= prog_relewancji
        ]
        item["oczekiwane"] = oczekiwane
        zapytania.append(item)

    kappa = oblicz_kappa_cohena(oceny_1, oceny_2)
    return zapytania, kappa


def oblicz_dcg(oceny: list[float], k: int) -> float:
    """Oblicza Discounted Cumulative Gain (DCG@k) dla stopniowanej relewancji."""
    return float(
        sum((2.0 ** rel - 1.0) / np.log2(i + 2) for i, rel in enumerate(oceny[: max(0, k)]))
    )


def oblicz_metryki(
    wyniki: list[dict[str, Any]],
    oczekiwane: list[str],
    k: int = TOP_K,
    qrels: dict[str, float] | None = None,
) -> dict[str, float | None]:
    """Liczy miary P@k, Recall@k, F1@k, F2@k, AP, RR oraz (z qrels) DCG@k i NDCG@10."""
    top_wyniki = wyniki[: max(0, k)]
    zestaw_oczekiwanych = set(oczekiwane)

    dcg_val: float | None = None
    ndcg10_val: float | None = None
    if qrels is not None:
        oceny_top_k = [float(qrels.get(str(d.get("id") or ""), 0.0)) for d in top_wyniki]
        oceny_top_10 = [float(qrels.get(str(d.get("id") or ""), 0.0)) for d in wyniki[:10]]
        idealne = sorted(qrels.values(), reverse=True)
        dcg_val = round(oblicz_dcg(oceny_top_k, k), 4)
        idcg10 = oblicz_dcg(idealne, 10)
        ndcg10_val = round(oblicz_dcg(oceny_top_10, 10) / idcg10, 4) if idcg10 > 0 else 0.0

    if not zestaw_oczekiwanych:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "f1_at_k": 0.0,
            "f2_at_k": 0.0,
            "ap": 0.0,
            "rr": 0.0,
            "dcg_at_k": dcg_val,
            "ndcg_at_10": ndcg10_val,
            "trafienia_w_top_k": 0.0,
        }

    trafienia = 0
    suma_precyzji = 0.0
    pierwsze_trafienie = 0.0

    for ranga, dok in enumerate(top_wyniki, start=1):
        dok_id = str(dok.get("id") or "")
        if dok_id in zestaw_oczekiwanych:
            trafienia += 1
            suma_precyzji += trafienia / ranga
            if pierwsze_trafienie == 0.0:
                pierwsze_trafienie = 1.0 / ranga

    precision = trafienia / k if k > 0 else 0.0
    recall = trafienia / len(zestaw_oczekiwanych)
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    f2 = (
        (5.0 * precision * recall) / (4.0 * precision + recall)
        if (4.0 * precision + recall) > 0
        else 0.0
    )
    ap = suma_precyzji / len(zestaw_oczekiwanych)

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "f1_at_k": round(f1, 4),
        "f2_at_k": round(f2, 4),
        "ap": round(ap, 4),
        "rr": round(pierwsze_trafienie, 4),
        "dcg_at_k": dcg_val,
        "ndcg_at_10": ndcg10_val,
        "trafienia_w_top_k": float(trafienia),
    }


def zmierz_wydajnosc(
    engine: SearchEngine,
    zapytania: list[dict[str, Any]],
    model: str,
    top_k: int = TOP_K,
    powtorzenia: int = 10,
) -> dict[str, Any]:
    """Mierzy czasy odpowiedzi bez cache (P50/P95/P99) oraz zbiera miary jakości."""
    liczba_powtorzen = max(1, int(powtorzenia))
    czasy_ms: list[float] = []
    metryki_zapytan: list[dict[str, float | None]] = []
    liczba_wynikow: list[int] = []

    # Warmup (pomijany w statystykach SLA)
    if zapytania:
        pierwsze = zapytania[0]
        engine.szukaj(
            zapytanie=pierwsze["zapytanie"],
            model=model,
            filtry=pierwsze.get("filtry"),
            top_k=top_k,
            uzyj_cache=False,
        )

    for przebieg in range(liczba_powtorzen):
        for item in zapytania:
            start = time.perf_counter()
            wyniki = engine.szukaj(
                zapytanie=item["zapytanie"],
                model=model,
                filtry=item.get("filtry"),
                top_k=top_k,
                uzyj_cache=False,
            )
            czasy_ms.append((time.perf_counter() - start) * 1000.0)

            if przebieg == 0:
                liczba_wynikow.append(len(wyniki))
                metryki_zapytan.append(
                    oblicz_metryki(
                        wyniki,
                        item.get("oczekiwane") or [],
                        k=top_k,
                        qrels=item.get("qrels"),
                    )
                )

    arr_czasy = np.asarray(czasy_ms, dtype=float) if czasy_ms else np.array([0.0])
    p50, p95, p99 = np.percentile(arr_czasy, [50, 95, 99])

    def _srednia(klucz: str) -> float | None:
        wartosci = [float(m[klucz]) for m in metryki_zapytan if m.get(klucz) is not None]
        return round(float(np.mean(wartosci)), 4) if wartosci else None

    return {
        "model": model,
        "liczba_zapytan": len(zapytania),
        "liczba_pomiarow_czasu": len(czasy_ms),
        "sredni_czas_ms": round(float(np.mean(arr_czasy)), 2),
        "p50_czasu_ms": round(float(p50), 2),
        "p95_czasu_ms": round(float(p95), 2),
        "p99_czasu_ms": round(float(p99), 2),
        "czasy_ms": [round(float(c), 2) for c in czasy_ms],
        "srednia_liczba_wynikow": round(float(np.mean(liczba_wynikow)) if liczba_wynikow else 0.0, 2),
        "precision_at_k": _srednia("precision_at_k"),
        "recall_at_k": _srednia("recall_at_k"),
        "f1_at_k": _srednia("f1_at_k"),
        "f2_at_k": _srednia("f2_at_k"),
        "map": _srednia("ap"),
        "mrr": _srednia("rr"),
        "dcg_at_k": _srednia("dcg_at_k"),
        "ndcg_at_10": _srednia("ndcg_at_10"),
        "szczegoly": metryki_zapytan,
    }


def generuj_wykresy(
    wyniki_ewaluacji: dict[str, Any],
    dokumenty: list[dict[str, Any]] | None = None,
    wyjscie_dir: Path = CHARTS_DIR,
    top_k: int = TOP_K,
) -> list[Path]:
    """Tworzy i zapisuje wykresy porównawcze dla modeli, SLA oraz zbioru danych."""
    wyjscie_dir.mkdir(parents=True, exist_ok=True)
    zapisane: list[Path] = []

    modele = [m for m in ("tfidf", "bm25") if m in wyniki_ewaluacji]
    if not modele:
        return zapisane

    # 1. Wykres słupkowy: miary jakości (P@K, Recall@K, F1@K, F2@K, MAP, MRR, opcjonalnie NDCG@10)
    czy_jest_ndcg = all(wyniki_ewaluacji[m].get("ndcg_at_10") is not None for m in modele)
    metryki_klucze = ["precision_at_k", "recall_at_k", "f1_at_k", "f2_at_k", "map", "mrr"]
    metryki_etykiety = [f"P@{top_k}", f"Recall@{top_k}", f"F1@{top_k}", f"F2@{top_k}", "MAP", "MRR"]
    if czy_jest_ndcg:
        metryki_klucze.append("ndcg_at_10")
        metryki_etykiety.append("NDCG@10")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(metryki_etykiety))
    szerokosc = 0.35

    for idx, model in enumerate(modele):
        wartosci = [float(wyniki_ewaluacji[model].get(k) or 0.0) for k in metryki_klucze]
        przesuniecie = (idx - (len(modele) - 1) / 2) * szerokosc
        bars = ax.bar(x + przesuniecie, wartosci, width=szerokosc, label=model.upper())
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=7.5)

    ax.set_title("Porównanie jakości wyszukiwania: TF-IDF vs BM25")
    ax.set_ylabel("Wartość miary")
    ax.set_xticks(x)
    ax.set_xticklabels(metryki_etykiety)
    ax.set_ylim(0.0, 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    sciezka_jakosc = wyjscie_dir / "porownanie_jakosci_modeli.png"
    fig.savefig(sciezka_jakosc, dpi=150)
    plt.close(fig)
    zapisane.append(sciezka_jakosc)

    # 2. Wykres słupkowy: SLA — średnia, P50, P95, P99 (ms)
    sla_klucze = ["sredni_czas_ms", "p50_czasu_ms", "p95_czasu_ms", "p99_czasu_ms"]
    sla_etykiety = ["Średnia", "P50", "P95", "P99"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x_s = np.arange(len(sla_etykiety))
    for idx, model in enumerate(modele):
        wartosci_s = [float(wyniki_ewaluacji[model].get(k) or 0.0) for k in sla_klucze]
        przesuniecie = (idx - (len(modele) - 1) / 2) * szerokosc
        bars = ax.bar(x_s + przesuniecie, wartosci_s, width=szerokosc, label=model.upper())
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)

    max_sla = max(
        float(wyniki_ewaluacji[m].get(k) or 0.0)
        for m in modele
        for k in sla_klucze
    )
    ax.set_title("Opóźnienia odpowiedzi SLA bez cache (ms)")
    ax.set_ylabel("Czas [ms]")
    ax.set_xticks(x_s)
    ax.set_xticklabels(sla_etykiety)
    if max_sla > 0:
        ax.set_ylim(0.0, max_sla * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", ncol=len(modele), frameon=False)
    fig.tight_layout()

    sciezka_czas = wyjscie_dir / "czas_odpowiedzi_modeli.png"
    fig.savefig(sciezka_czas, dpi=150)
    plt.close(fig)
    zapisane.append(sciezka_czas)

    # 3. Wykres diagnostyczny IR: rozkład opóźnień SLA (boxplot)
    dane_czasow = [wyniki_ewaluacji[m].get("czasy_ms") or [] for m in modele]
    if all(dane_czasow):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.boxplot(dane_czasow)
        ax.set_xticks(np.arange(1, len(modele) + 1))
        ax.set_xticklabels([m.upper() for m in modele])
        ax.set_title("Rozkład opóźnień SLA zapytań (bez cache)")
        ax.set_ylabel("Czas odpowiedzi [ms]")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()

        sciezka_sla = wyjscie_dir / "rozklad_opoznien_sla.png"
        fig.savefig(sciezka_sla, dpi=150)
        plt.close(fig)
        zapisane.append(sciezka_sla)

    # 4. Wykres rozkładu języków w korpusie (skala logarytmiczna)
    if dokumenty:
        zliczanie: dict[str, int] = {}
        for dok in dokumenty:
            kod = str(dok.get("jezyk") or "unknown")
            zliczanie[kod] = zliczanie.get(kod, 0) + 1

        top_jezyki = sorted(zliczanie.items(), key=lambda kv: kv[1], reverse=True)[:8]
        if top_jezyki:
            etykiety_j = [k for k, _ in top_jezyki]
            liczebnosci_j = [v for _, v in top_jezyki]

            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            bars = ax.barh(etykiety_j[::-1], liczebnosci_j[::-1])
            ax.set_xscale("log")
            ax.bar_label(bars, padding=4, fontsize=8)
            ax.set_xlim(right=max(liczebnosci_j) * 2.5)
            ax.set_title("Najczęstsze języki dokumentów w korpusie (skala log)")
            ax.set_xlabel("Liczba rekordów [skala logarytmiczna]")
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            fig.tight_layout()

            sciezka_jezyki = wyjscie_dir / "rozklad_jezykow_korpusu.png"
            fig.savefig(sciezka_jezyki, dpi=150)
            plt.close(fig)
            zapisane.append(sciezka_jezyki)

        # 5. Histogram długości tekstów w korpusie
        dlugosci = [int(d.get("dlugosc_tekstu") or 0) for d in dokumenty if d.get("dlugosc_tekstu")]
        if dlugosci:
            granica = float(np.percentile(dlugosci, 95))
            dlugosci_przyciete = [x for x in dlugosci if x <= granica]

            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            ax.hist(dlugosci_przyciete, bins=30, edgecolor="white")
            ax.set_title("Rozkład długości tekstów dokumentów (do 95. percentyla)")
            ax.set_xlabel("Długość tekstu [znaki]")
            ax.set_ylabel("Liczba dokumentów")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            fig.tight_layout()

            sciezka_hist = wyjscie_dir / "histogram_dlugosci_tekstow.png"
            fig.savefig(sciezka_hist, dpi=150)
            plt.close(fig)
            zapisane.append(sciezka_hist)

        # 6. Heatmapa korelacji cech liczbowych dokumentów
        pola = ["popularnosc", "liczba_autorow", "liczba_tematow", "dlugosc_tekstu"]
        etykiety_pol = ["Popularność", "Liczba autorów", "Liczba tematów", "Długość tekstu"]
        macierz_danych = np.array(
            [[float(d.get(p) or 0) for p in pola] for d in dokumenty],
            dtype=float,
        )
        if macierz_danych.shape[0] > 1:
            korelacja = np.corrcoef(macierz_danych, rowvar=False)
            korelacja = np.nan_to_num(korelacja, nan=0.0)

            fig, ax = plt.subplots(figsize=(6.2, 5.2))
            im = ax.imshow(korelacja, cmap="coolwarm", vmin=-1.0, vmax=1.0)
            fig.colorbar(im, ax=ax, shrink=0.8)

            ax.set_xticks(np.arange(len(etykiety_pol)))
            ax.set_yticks(np.arange(len(etykiety_pol)))
            ax.set_xticklabels(etykiety_pol, rotation=20, ha="right")
            ax.set_yticklabels(etykiety_pol)
            ax.set_title("Korelacja cech liczbowych dokumentów")

            for i in range(len(etykiety_pol)):
                for j in range(len(etykiety_pol)):
                    ax.text(j, i, f"{korelacja[i, j]:.2f}", ha="center", va="center", color="black")

            fig.tight_layout()
            sciezka_heat = wyjscie_dir / "heatmapa_korelacji_cech.png"
            fig.savefig(sciezka_heat, dpi=150)
            plt.close(fig)
            zapisane.append(sciezka_heat)

    return zapisane


def uruchom_ewaluacje(
    top_k: int = TOP_K,
    przygotuj_qrels: bool = False,
    powtorzenia: int = 10,
) -> dict[str, Any]:
    """Przeprowadza pełną ewaluację modeli oraz generuje wykresy i raport JSON."""
    engine = SearchEngine()

    if przygotuj_qrels:
        eksportuj_szablon_qrels(engine, sciezka=QRELS_TEMPLATE_PATH, top_k=top_k)
        return {}

    dane_qrels = wczytaj_qrels(QRELS_PATH, prog_relewancji=PROG_RELEWANCJI)
    if dane_qrels is not None:
        zapytania, kappa = dane_qrels
        tryb = "qrels_reczne"
        print(f"Tryb: ręczne qrels ({QRELS_PATH.name}) | kappa Cohena = {kappa}")
    else:
        if not QRELS_TEMPLATE_PATH.exists():
            eksportuj_szablon_qrels(engine, sciezka=QRELS_TEMPLATE_PATH, top_k=top_k)
        zapytania = wczytaj_zapytania_testowe(engine=engine)
        kappa = None
        tryb = "heurystyczny_bez_qrels"
        print(
            "Uwaga: brak wypełnionego qrels.csv — działam w trybie heurystycznym "
            "(DCG/NDCG@10 i kappa Cohena ustawione na null)."
        )

    wyniki: dict[str, Any] = {
        "meta": {
            "tryb_ewaluacji": tryb,
            "top_k": top_k,
            "powtorzenia_czasu": max(1, int(powtorzenia)),
            "prog_relewancji": PROG_RELEWANCJI,
            "kappa_cohena": kappa,
        }
    }

    for model in ("tfidf", "bm25"):
        statystyki = zmierz_wydajnosc(
            engine, zapytania, model=model, top_k=top_k, powtorzenia=powtorzenia
        )
        wyniki[model] = statystyki
        ndcg_txt = (
            f"NDCG@10={statystyki['ndcg_at_10']:.4f} | "
            if statystyki["ndcg_at_10"] is not None
            else ""
        )
        print(
            f"[{model.upper()}] P@{top_k}={statystyki['precision_at_k']:.4f} | "
            f"Recall@{top_k}={statystyki['recall_at_k']:.4f} | "
            f"F1@{top_k}={statystyki['f1_at_k']:.4f} | "
            f"F2@{top_k}={statystyki['f2_at_k']:.4f} | "
            f"MAP={statystyki['map']:.4f} | "
            f"MRR={statystyki['mrr']:.4f} | "
            f"{ndcg_txt}"
            f"P50={statystyki['p50_czasu_ms']:.2f} ms | "
            f"P95={statystyki['p95_czasu_ms']:.2f} ms | "
            f"P99={statystyki['p99_czasu_ms']:.2f} ms"
        )

    wykresy = generuj_wykresy(wyniki, dokumenty=engine.dokumenty, top_k=top_k)
    print(f"Zapisano wykresów: {len(wykresy)} -> {CHARTS_DIR}")

    sciezka_raport = CHARTS_DIR / "raport_ewaluacji.json"
    with open(sciezka_raport, "w", encoding="utf-8") as f:
        json.dump(wyniki, f, ensure_ascii=False, indent=2)
    print(f"Zapisano raport JSON -> {sciezka_raport}")
    return wyniki


if __name__ == "__main__":
    uruchom_ewaluacje(przygotuj_qrels="--przygotuj-qrels" in sys.argv)
