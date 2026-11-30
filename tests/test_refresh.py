"""Tests de la reingesta incremental (sin red: los fetchers se inyectan).

Lo que se protege es lo que hace viable correr esto a diario: **pedir solo los
partidos nuevos**. Árbitros y cuotas son una petición por partido; pedir los
5.219 serían ~50 minutos y el job de Actions tiene 45. Y el caché nunca debe
encoger, porque si la fuente deja de publicar un partido ya guardado, ese
partido desaparecería del dataset sin un solo aviso.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from nba_sh.ingest.refresh import (
    OFFICIALS_COLUMNS,
    grow_cache,
    missing_ids,
    read_cache,
    refresh_odds,
    refresh_officials,
)
from nba_sh.schemas import ODDS_COLUMNS, TIMING_CLOSE, TIMING_OPEN


def _officials(game_ids: Sequence[str]) -> pd.DataFrame:
    """Asignación arbitral sintética, una fila por partido."""
    return pd.DataFrame(
        [
            {
                "game_id": str(game_id),
                "n_officials": 3,
                "official_1": "A",
                "official_2": "B",
                "official_3": "C",
            }
            for game_id in game_ids
        ]
    )


def _odds(
    game_ids: Sequence[str], *, book: str = "DraftKings", total: float = 213.5
) -> pd.DataFrame:
    """Línea de cierre sintética en el esquema canónico."""
    rows = []
    for game_id in game_ids:
        row: dict[str, object] = dict.fromkeys(ODDS_COLUMNS, float("nan"))
        row.update(
            {
                "game_id": str(game_id),
                "book": book,
                "timing": TIMING_CLOSE,
                "spread_home": -3.5,
                "total_line": total,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


class _Spy:
    """Fetcher que recuerda qué se le pidió."""

    def __init__(self, builder) -> None:
        self.builder = builder
        self.asked: list[list[str]] = []

    def __call__(self, game_ids: Sequence[str]) -> pd.DataFrame:
        self.asked.append([str(value) for value in game_ids])
        return self.builder(game_ids)


# --- lo que decide si esto cabe en el job -----------------------------


def test_a_full_cache_asks_for_nothing(tmp_path: Path) -> None:
    """Con todo en caché no se hace ni una petición.

    El ciclo corre tres veces al día: si esto pidiera el histórico entero,
    serían ~5.200 peticiones por corrida y el job (45 min) moriría.
    """
    cache = tmp_path / "officials.parquet"
    _officials(["1", "2", "3"]).to_parquet(cache, index=False)
    spy = _Spy(_officials)

    table = refresh_officials(["1", "2", "3"], cache_path=cache, fetch=spy)

    assert spy.asked == []
    assert sorted(table["game_id"]) == ["1", "2", "3"]


def test_only_the_new_games_are_requested(tmp_path: Path) -> None:
    """Una jornada nueva son una decena de peticiones, no el histórico."""
    cache = tmp_path / "officials.parquet"
    _officials(["1", "2"]).to_parquet(cache, index=False)
    spy = _Spy(_officials)

    table = refresh_officials(["1", "2", "3", "4"], cache_path=cache, fetch=spy)

    assert spy.asked == [["3", "4"]]
    assert sorted(table["game_id"]) == ["1", "2", "3", "4"]
    # Y queda guardado, para que la corrida siguiente tampoco los pida.
    assert sorted(pd.read_parquet(cache)["game_id"].astype(str)) == ["1", "2", "3", "4"]


def test_a_numeric_game_id_in_the_cache_is_not_a_cache_miss(tmp_path: Path) -> None:
    """Los parquet guardan ``game_id`` como int o como str según la fuente.

    Comparar los dos conjuntos sin normalizar no da error: pide otra vez los
    5.219 partidos y revienta el job, en silencio.
    """
    cache = tmp_path / "officials.parquet"
    numeric = _officials(["1", "2"]).assign(game_id=lambda f: f["game_id"].astype(int))
    numeric.to_parquet(cache, index=False)
    spy = _Spy(_officials)

    refresh_officials(["1", "2"], cache_path=cache, fetch=spy)

    assert spy.asked == []


def test_repeated_ids_are_asked_once() -> None:
    """Un ``game_id`` duplicado en la entrada no se pide dos veces."""
    assert missing_ids(["7", "7", "8"], _officials(["1"])) == ["7", "8"]
    # Y se respeta el orden de llegada, que hace el log legible.
    assert missing_ids(["9", "3", "5"], pd.DataFrame()) == ["9", "3", "5"]


# --- el caché crece, nunca se reemplaza ------------------------------


def test_the_cache_keeps_what_the_fresh_batch_does_not_mention() -> None:
    """Lo nuevo se suma a lo viejo; no lo sustituye."""
    grown = grow_cache(_officials(["1", "2"]), _officials(["3"]), key=["game_id"])

    assert sorted(grown["game_id"]) == ["1", "2", "3"]


def test_a_duplicate_is_replaced_by_the_fresh_row() -> None:
    """Si la fuente corrige un partido, gana el dato nuevo."""
    cached = _officials(["1"])
    fresh = _officials(["1"]).assign(official_1="Z")

    grown = grow_cache(cached, fresh, key=["game_id"])

    assert len(grown) == 1
    assert grown.iloc[0]["official_1"] == "Z"


def test_an_empty_cache_is_the_schema(tmp_path: Path) -> None:
    """La primera corrida no tiene caché y no por eso falla."""
    empty = read_cache(tmp_path / "no-existe.parquet", OFFICIALS_COLUMNS)

    assert empty.empty
    assert list(empty.columns) == list(OFFICIALS_COLUMNS)


# --- cuotas: la clave de deduplicado lleva libro y momento ------------


def test_odds_keep_one_row_per_game_timing_and_book(tmp_path: Path) -> None:
    """Un partido tiene varias filas legítimas: apertura, cierre, libros."""
    cache = tmp_path / "odds.parquet"
    existing = _odds(["1"])
    opening = existing.assign(timing=TIMING_OPEN, total_line=215.5)
    pd.concat([existing, opening], ignore_index=True).to_parquet(cache, index=False)
    spy = _Spy(lambda ids: _odds(ids, total=228.5))

    table = refresh_odds(["1", "2"], cache_path=cache, fetch=spy)

    assert spy.asked == [["2"]]
    # Las dos filas del partido 1 sobreviven: no se pisan entre ellas.
    uno = table[table["game_id"] == "1"]
    assert sorted(uno["timing"]) == [TIMING_CLOSE, TIMING_OPEN]
    assert len(table[table["game_id"] == "2"]) == 1
    assert list(table.columns) == list(ODDS_COLUMNS)


def test_odds_without_a_cache_start_from_scratch(tmp_path: Path) -> None:
    """Sin caché se piden todos: es la primera corrida, y está bien."""
    cache = tmp_path / "odds.parquet"
    spy = _Spy(_odds)

    table = refresh_odds(["1", "2"], cache_path=cache, fetch=spy)

    assert spy.asked == [["1", "2"]]
    assert sorted(table["game_id"]) == ["1", "2"]
    assert cache.exists()


def test_a_source_that_returns_nothing_leaves_the_cache_alone(tmp_path: Path) -> None:
    """Si la fuente no publica el partido, el caché se queda como estaba."""
    cache = tmp_path / "odds.parquet"
    _odds(["1"]).to_parquet(cache, index=False)
    spy = _Spy(lambda ids: pd.DataFrame(columns=list(ODDS_COLUMNS)))

    table = refresh_odds(["1", "2"], cache_path=cache, fetch=spy)

    assert spy.asked == [["2"]]
    assert sorted(table["game_id"]) == ["1"]
