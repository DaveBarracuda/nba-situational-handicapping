"""Reingesta incremental del histórico: el snapshot al día, cada día.

El ciclo de paper-trading entrenaba con el último snapshot del disco y **nada
lo reconstruía**. El 30 de noviembre de 2026 el snapshot más reciente tenía su
último partido jugado el **20**: diez días y nueve jornadas de retraso en unas
ventanas de forma de diez partidos.

No fallaba al azar. Medido sobre los siete partidos de aquel día, el histórico
congelado inflaba **todos** los totales esperados (−6.37 puntos de media al
refrescar, los siete en la misma dirección), empujaba al local +2.56 puntos y
+7.8 pp de probabilidad, y en un caso la movía 25 pp. Por eso el motor solo
encontraba *overs*: de las trece apuestas de totales del libro, **once** fueron
over, con ROI −25.8%. Lo que parecían edges de +20 pp eran el sesgo.

Lo que hace que esto pueda correr a diario es que es **incremental**. Los
árbitros y las cuotas de cierre son una petición por partido: pedirlos todos
serían 5.219 peticiones y ~50 minutos, más que el límite del job. Aquí solo se
piden los ``game_id`` que el caché no tiene —una decena al día— y el caché
nunca se reescribe con menos de lo que tenía.

Las demás fuentes son volcados de temporada completa (hoopR) o pocas
peticiones agregadas (el scoreboard de ESPN), así que se traen enteras.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd

from nba_sh.ingest.espn_odds import fetch_game_odds, prefer_odds
from nba_sh.ingest.espn_source import (
    build_referee_tables,
    fetch_dataset,
    fetch_officials,
)
from nba_sh.ingest.hoopr_source import (
    DEFAULT_CACHE_DIR,
    apply_exact_possessions,
    build_availability,
    download_box_scores,
    load_box_scores,
)
from nba_sh.ingest.pbp_source import (
    PBP_PREFIX,
    closing_spreads,
    download_play_by_play,
    load_shot_quality,
)
from nba_sh.schemas import ODDS_COLUMNS, Dataset, empty_frame
from nba_sh.storage import Storage

LOGGER = logging.getLogger(__name__)

# Las cinco temporadas del dataset. Vivían escritas a mano en cada script de
# construcción; aquí están una vez.
REAL_SEASONS: tuple[str, ...] = (
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
    "2026-27",
)
OFFICIALS_CACHE = Path("data/raw/officials/officials.parquet")
ODDS_CACHE = Path("data/raw/espn_odds/odds.parquet")
SNAPSHOT_LABEL = "real_fresh"
OFFICIALS_COLUMNS = (
    "game_id",
    "n_officials",
    "official_1",
    "official_2",
    "official_3",
)

OfficialsFetcher = Callable[[Sequence[str]], pd.DataFrame]
OddsFetcher = Callable[[Sequence[str]], pd.DataFrame]


def read_cache(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    """Caché de disco, o el esquema vacío si no existe todavía.

    ``game_id`` siempre sale como texto: los parquet de distintas fuentes lo
    guardan como int o como str, y comparar los dos conjuntos falla en
    silencio —pide de nuevo los 5.219 partidos y revienta el límite del job.
    """
    if not Path(path).exists():
        return empty_frame(tuple(columns))
    frame = pd.read_parquet(path)
    if "game_id" in frame.columns:
        frame["game_id"] = frame["game_id"].astype(str)
    return frame


def missing_ids(wanted: Sequence[str], cached: pd.DataFrame) -> list[str]:
    """``game_id`` pedidos que el caché no tiene, sin repetir y en orden."""
    known = (
        set(cached["game_id"].astype(str))
        if cached is not None and not cached.empty and "game_id" in cached.columns
        else set()
    )
    seen: set[str] = set()
    pending: list[str] = []
    for value in wanted:
        key = str(value)
        if key in known or key in seen:
            continue
        seen.add(key)
        pending.append(key)
    return pending


def grow_cache(
    cached: pd.DataFrame, fresh: pd.DataFrame, *, key: Sequence[str]
) -> pd.DataFrame:
    """Caché + lo nuevo, quedándose con lo nuevo ante un duplicado.

    ``key`` tiene que ser la clave **natural** del caché. Las cuotas llevan
    varias filas legítimas por partido —apertura y cierre, y un libro cada
    una—, así que deduplicar solo por ``game_id`` fusionaría la apertura con
    el cierre y perdería una sin avisar de nada: el dataset saldría con menos
    líneas y entrenaría igual. Es la misma forma del fallo que ya puso los
    totales de O/U a cero una vez. Lo protege
    ``test_odds_keep_one_row_per_game_timing_and_book``.
    """
    frames = [frame for frame in (cached, fresh) if frame is not None]
    usable = [frame.copy() for frame in frames if not frame.empty]
    if not usable:
        return cached if cached is not None else fresh
    for frame in usable:
        if "game_id" in frame.columns:
            frame["game_id"] = frame["game_id"].astype(str)
    return (
        pd.concat(usable, ignore_index=True)
        .drop_duplicates(subset=list(key), keep="last")
        .reset_index(drop=True)
    )


def refresh_officials(
    game_ids: Sequence[str],
    *,
    cache_path: Path = OFFICIALS_CACHE,
    fetch: OfficialsFetcher = fetch_officials,
) -> pd.DataFrame:
    """Asignaciones arbitrales, pidiendo solo los partidos que falten."""
    cached = read_cache(cache_path, OFFICIALS_COLUMNS)
    pending = missing_ids(game_ids, cached)
    LOGGER.info(
        "árbitros: %d en caché, %d por pedir",
        0 if cached.empty else cached["game_id"].nunique(),
        len(pending),
    )
    if not pending:
        return cached
    grown = grow_cache(cached, fetch(pending), key=["game_id"])
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    grown.to_parquet(cache_path, index=False)
    LOGGER.info("árbitros: caché a %d partidos", grown["game_id"].nunique())
    return grown


def refresh_odds(
    game_ids: Sequence[str],
    *,
    cache_path: Path = ODDS_CACHE,
    fetch: OddsFetcher = fetch_game_odds,
) -> pd.DataFrame:
    """Líneas de apertura y cierre, pidiendo solo los partidos que falten."""
    cached = read_cache(cache_path, ODDS_COLUMNS)
    pending = missing_ids(game_ids, cached)
    LOGGER.info(
        "cuotas: %d partidos en caché, %d por pedir",
        0 if cached.empty else cached["game_id"].nunique(),
        len(pending),
    )
    if not pending:
        return cached
    fresh = fetch(pending)
    if fresh is None or fresh.empty:
        return cached
    grown = grow_cache(cached, fresh, key=["game_id", "timing", "book"])
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    grown.to_parquet(cache_path, index=False)
    LOGGER.info("cuotas: caché a %d partidos", grown["game_id"].nunique())
    return grown


def refresh_dataset(
    seasons: Sequence[str] = REAL_SEASONS,
    *,
    hoopr_dir: Path = DEFAULT_CACHE_DIR,
    officials_cache: Path = OFFICIALS_CACHE,
    odds_cache: Path = ODDS_CACHE,
    current_season: str | None = None,
) -> Dataset:
    """Dataset completo al día, siguiendo la receta de §4b del README.

    Args:
        seasons: temporadas a ingerir, de la más vieja a la más nueva.
        hoopr_dir: caché de los volcados de hoopR.
        officials_cache: parquet acumulado de asignaciones arbitrales.
        odds_cache: parquet acumulado de líneas de la core API de ESPN.
        current_season: temporada cuyos volcados se **redescargan** aunque
            estén en caché, porque crecen cada noche. Por defecto, la última
            de ``seasons``. Las cerradas no se vuelven a bajar.
    """
    live = current_season or seasons[-1]
    LOGGER.info("refresco: volcados de hoopR de %s", live)
    download_box_scores([live], cache_dir=hoopr_dir, force=True)
    download_play_by_play([live], cache_dir=hoopr_dir, force=True)

    dataset = fetch_dataset(seasons)
    box = load_box_scores(seasons, cache_dir=hoopr_dir)
    team_box = box.canonical_team
    games, _ = apply_exact_possessions(dataset.games, team_box)
    game_ids = [str(value) for value in games["game_id"]]

    officials = refresh_officials(game_ids, cache_path=officials_cache)
    games, referees = build_referee_tables(games, officials, team_box)

    espn_odds = refresh_odds(game_ids, cache_path=odds_cache)
    # El spread del play-by-play solo rellena lo que a la core API le falte:
    # ``prefer_odds`` deja una fila por momento y manda la core API, que es la
    # que trae el total y los precios con el libro nombrado.
    pbp_files = sorted(Path(hoopr_dir).glob(f"{PBP_PREFIX}_*.parquet"))
    odds = prefer_odds(espn_odds, closing_spreads(pbp_files))

    refreshed = replace(
        dataset,
        games=games,
        team_box=team_box,
        referees=referees,
        shot_quality=load_shot_quality(seasons, cache_dir=hoopr_dir),
        injuries=build_availability(games, box.player),
        odds=odds,
    )
    played = games.dropna(subset=["home_score"])
    if not played.empty:
        LOGGER.info(
            "refresco: %d partidos, último jugado %s",
            len(games),
            pd.to_datetime(played["game_date"]).max().date(),
        )
    return refreshed


def refresh_snapshot(
    seasons: Sequence[str] = REAL_SEASONS,
    *,
    storage: Storage | None = None,
    label: str = SNAPSHOT_LABEL,
    hoopr_dir: Path = DEFAULT_CACHE_DIR,
    officials_cache: Path = OFFICIALS_CACHE,
    odds_cache: Path = ODDS_CACHE,
    current_season: str | None = None,
) -> tuple[Path, Dataset]:
    """Reingesta y escribe un snapshot nuevo. Nunca sobrescribe el anterior."""
    store = storage or Storage()
    dataset = refresh_dataset(
        seasons,
        hoopr_dir=hoopr_dir,
        officials_cache=officials_cache,
        odds_cache=odds_cache,
        current_season=current_season,
    )
    return store.write_snapshot(dataset, label=label), dataset


__all__ = [
    "ODDS_CACHE",
    "OFFICIALS_CACHE",
    "OFFICIALS_COLUMNS",
    "REAL_SEASONS",
    "SNAPSHOT_LABEL",
    "grow_cache",
    "missing_ids",
    "read_cache",
    "refresh_dataset",
    "refresh_odds",
    "refresh_officials",
    "refresh_snapshot",
]
