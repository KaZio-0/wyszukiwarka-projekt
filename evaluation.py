from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import json


from config import BASE_DIR, TOP_K
from search_engine import SearchEngine

CHARTS_DIR = Path(BASE_DIR) / "wykresy"


def wczytaj_zapytania_testowe(
    engine: SearchEngine | None = None,
) -> list[dict[str, Any]]:
    """Zwraca zestaw zapytan testowych wraz z oczekiwanymi trafieniami do ewaluacji."""
    szablony = [
        {
            "zapytanie": "history europe war",
            "slowa_kluczowe": ["history", "europe", "war"],
            "filtry": None,
        },
        {
            "zapytanie": "science astronomy physics",
            "slowa_kluczowe": ["science", "astronomy", "physics", "nature"],
            "filtry": None,
        },
        {
            "zapytanie": "philosophy ethics mind",
            "slowa_kluczowe": ["philosophy", "ethics", "mind", "reason"],
            "filtry": None,
        },
        {
            "zapytanie": "poetry love sonnets",
            "slowa_kluczowe": ["poetry", "poem", "poems", "sonnets", "love"],
            "filtry": None,
        },
        {
            "zapytanie": "adventure sea voyage",
            "slowa_kluczowe": ["sea", "voyage", "ship", "island", "adventure"],
            "filtry": None,
        },
        {
            "zapytanie": "french literature novel",
            "slowa_kluczowe": ["french", "novel", "paris", "france"],
            "filtry": {"jezyk": "en"},
        },
    ]

    zapytania: list[dict[str, Any]] = []
    dokumenty = engine.dokumenty if engine is not None else []

    for pozycja in szablony:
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
                "zapytanie": pozycja["zapytanie"],
                "filtry": pozycja["filtry"],
                "oczekiwane": oczekiwane_ids,
            }
        )

    return zapytania


def oblicz_metryki(
    wyniki: list[dict[str, Any]],
    oczekiwane: list[str],
    k: int = TOP_K,
) -> dict[str, float]:
    """Liczy miary jakosci wyszukiwania (P@k, Recall@k, F1@k, AP) dla pojedynczego zapytania."""
    top_wyniki = wyniki[: max(0, k)]
    zestaw_oczekiwanych = set(oczekiwane)

    if not zestaw_oczekiwanych:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "f1_at_k": 0.0,
            "ap": 0.0,
            "trafienia_w_top_k": 0.0,
            "rr": 0.0,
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
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    ap = suma_precyzji / len(zestaw_oczekiwanych)

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "f1_at_k": round(f1, 4),
        "ap": round(ap, 4),
        "trafienia_w_top_k": float(trafienia),
        "rr": round(pierwsze_trafienie, 4),
    }


def zmierz_wydajnosc(
    engine: SearchEngine,
    zapytania: list[dict[str, Any]],
    model: str,
    top_k: int = TOP_K,
) -> dict[str, Any]:
    """Mierzy czasy odpowiedzi i zbiera statystyki jakosci oraz dzialania wskazanego modelu."""
    czasy_ms: list[float] = []
    metryki_zapytan: list[dict[str, float]] = []
    liczba_wynikow: list[int] = []

    for item in zapytania:
        zapytanie = item["zapytanie"]
        filtry = item.get("filtry")
        oczekiwane = item.get("oczekiwane") or []

        start = time.perf_counter()
        wyniki = engine.szukaj(
            zapytanie=zapytanie,
            model=model,
            filtry=filtry,
            top_k=top_k,
        )
        czas_ms = (time.perf_counter() - start) * 1000.0

        czasy_ms.append(czas_ms)
        liczba_wynikow.append(len(wyniki))
        metryki_zapytan.append(oblicz_metryki(wyniki, oczekiwane, k=top_k))

    arr_czasy = np.asarray(czasy_ms, dtype=float) if czasy_ms else np.array([0.0])
    sredni_p = float(np.mean([m["precision_at_k"] for m in metryki_zapytan])) if metryki_zapytan else 0.0
    sredni_r = float(np.mean([m["recall_at_k"] for m in metryki_zapytan])) if metryki_zapytan else 0.0
    sredni_f1 = float(np.mean([m["f1_at_k"] for m in metryki_zapytan])) if metryki_zapytan else 0.0
    map_score = float(np.mean([m["ap"] for m in metryki_zapytan])) if metryki_zapytan else 0.0
    mrr_score = float(np.mean([m["rr"] for m in metryki_zapytan])) if metryki_zapytan else 0.0

    return {
        "model": model,
        "liczba_zapytan": len(zapytania),
        "sredni_czas_ms": round(float(np.mean(arr_czasy)), 2),
        "mediana_czasu_ms": round(float(np.median(arr_czasy)), 2),
        "p95_czasu_ms": round(float(np.percentile(arr_czasy, 95)), 2),
        "srednia_liczba_wynikow": round(float(np.mean(liczba_wynikow)) if liczba_wynikow else 0.0, 2),
        "precision_at_k": round(sredni_p, 4),
        "recall_at_k": round(sredni_r, 4),
        "f1_at_k": round(sredni_f1, 4),
        "map": round(map_score, 4),
        "szczegoly": metryki_zapytan,
        "mrr": round(mrr_score, 4),
    }


def generuj_wykresy(
    wyniki_ewaluacji: dict[str, Any],
    dokumenty: list[dict[str, Any]] | None = None,
    wyjscie_dir: Path = CHARTS_DIR,
) -> list[Path]:
    """Tworzy i zapisuje wykresy porownawcze dla modeli oraz analizowanego zbioru."""
    wyjscie_dir.mkdir(parents=True, exist_ok=True)
    zapisane: list[Path] = []

    modele = [m for m in ("tfidf", "bm25") if m in wyniki_ewaluacji]
    if not modele:
        return zapisane

    # 1. Wykres słupkowy: porównanie miar jakości (P@K, Recall@K, F1@K, MAP)
    metryki_klucze = ["precision_at_k", "recall_at_k", "f1_at_k", "map"]
    metryki_etykiety = [f"P@{TOP_K}", f"Recall@{TOP_K}", f"F1@{TOP_K}", "MAP"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(metryki_etykiety))
    szerokosc = 0.35

    for idx, model in enumerate(modele):
        wartosci = [wyniki_ewaluacji[model].get(k, 0.0) for k in metryki_klucze]
        przesuniecie = (idx - (len(modele) - 1) / 2) * szerokosc
        bars = ax.bar(x + przesuniecie, wartosci, width=szerokosc, label=model.upper())
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)

    ax.set_title("Porównanie jakości wyszukiwania: TF-IDF vs BM25")
    ax.set_ylabel("Wartość miary")
    ax.set_xticks(x)
    ax.set_xticklabels(metryki_etykiety)
    ax.set_ylim(0.0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    sciezka_jakosc = wyjscie_dir / "porownanie_jakosci_modeli.png"
    fig.savefig(sciezka_jakosc, dpi=150)
    plt.close(fig)
    zapisane.append(sciezka_jakosc)

    # 2. Wykres słupkowy: średni czas odpowiedzi i P95 (ms)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    srednie_ms = [wyniki_ewaluacji[m].get("sredni_czas_ms", 0.0) for m in modele]
    p95_ms = [wyniki_ewaluacji[m].get("p95_czasu_ms", 0.0) for m in modele]

    x_m = np.arange(len(modele))
    ax.bar(x_m - 0.17, srednie_ms, width=0.34, label="Średni czas [ms]")
    ax.bar(x_m + 0.17, p95_ms, width=0.34, label="Percentyl P95 [ms]")

    ax.set_title("Czas odpowiedzi zapytań (ms)")
    ax.set_ylabel("Czas [ms]")
    ax.set_xticks(x_m)
    ax.set_xticklabels([m.upper() for m in modele])
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    sciezka_czas = wyjscie_dir / "czas_odpowiedzi_modeli.png"
    fig.savefig(sciezka_czas, dpi=150)
    plt.close(fig)
    zapisane.append(sciezka_czas)

    # 3. Wykres rozkładu języków w korpusie (jeśli przekazano dokumenty)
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
            ax.barh(etykiety_j[::-1], liczebnosci_j[::-1])
            ax.set_title("Najczęstsze języki dokumentów w korpusie")
            ax.set_xlabel("Liczba rekordów")
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            fig.tight_layout()

            sciezka_jezyki = wyjscie_dir / "rozklad_jezykow_korpusu.png"
            fig.savefig(sciezka_jezyki, dpi=150)
            plt.close(fig)
            zapisane.append(sciezka_jezyki)

        # 4. Histogram: rozkład długości tekstów (opis + tytuł) w korpusie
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

        # 5. Heatmapa korelacji cech liczbowych dokumentów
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


def uruchom_ewaluacje(top_k: int = TOP_K) -> dict[str, Any]:
    """Przeprowadza pelna ewaluacje modeli wyszukiwawczych i generuje raport/wykresy."""
    engine = SearchEngine()
    zapytania = wczytaj_zapytania_testowe(engine=engine)

    wyniki: dict[str, Any] = {}
    for model in ("tfidf", "bm25"):
        statystyki = zmierz_wydajnosc(engine, zapytania, model=model, top_k=top_k)
        wyniki[model] = statystyki
        print(
            f"[{model.upper()}] P@{top_k}={statystyki['precision_at_k']:.4f} | "
            f"Recall@{top_k}={statystyki['recall_at_k']:.4f} | "
            f"F1@{top_k}={statystyki['f1_at_k']:.4f} | "
            f"MAP={statystyki['map']:.4f} | "
            f"MRR={statystyki['mrr']:.4f} | "
            f"średni czas={statystyki['sredni_czas_ms']:.2f} ms"
        )

    wykresy = generuj_wykresy(wyniki, dokumenty=engine.dokumenty)
    print(f"Zapisano wykresów: {len(wykresy)} -> {CHARTS_DIR}")
    sciezka_raport = CHARTS_DIR / "raport_ewaluacji.json"
    with open(sciezka_raport, "w", encoding="utf-8") as f:
        json.dump(wyniki, f, ensure_ascii=False, indent=2)
    print(f"Zapisano raport JSON -> {sciezka_raport}")
    return wyniki


if __name__ == "__main__":
    uruchom_ewaluacje()
