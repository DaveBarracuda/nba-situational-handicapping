"""Puente de identificadores entre nba_api y el resto del proyecto.

El proyecto está cableado con **ids de ESPN**: ``game_id`` 401909450,
``athlete_id`` 1966 para LeBron James. ``nba_api`` habla **ids de NBA Stats**:
``0022601202`` y ``personId`` 2544. No comparten ninguna clave, y los ids de
NBA tampoco son cronológicos —el DET-BOS del 5 de diciembre de 2026 es el
``0022601201`` y el ATL-PHI del día 4 es el ``0022601202``—, así que no se
pueden deducir: hay que emparejar.

Lo que sí comparten las dos fuentes es **(fecha, local, visitante)**. Medido
sobre la temporada 2026-27 completa, ese emparejamiento resuelve los 335
partidos que NBA Stats devuelve, sin un solo ``nba_game_id`` repetido.

Para los jugadores el puente es el **nombre normalizado**. Medido sobre 11
jornadas, los 281 jugadores activos emparejaron, el 100%. Es fiable porque
solo se compara dentro de un mismo partido y equipo, donde no hay dos nombres
iguales; el módulo descarta de todos modos cualquier nombre ambiguo antes de
usarlo.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Sequence

import pandas as pd

LOGGER = logging.getLogger(__name__)

CROSSWALK_KEY: tuple[str, ...] = ("game_date", "home_team", "away_team")
CROSSWALK_COLUMNS: tuple[str, ...] = ("game_id", "nba_game_id")

# Sufijos de linaje: las dos fuentes no coinciden en escribirlos ("Jalen
# Smith Jr." contra "Jalen Smith"), y nunca distinguen a dos jugadores del
# mismo equipo, así que se quitan.
NAME_SUFFIXES: frozenset[str] = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})


def normalize_name(value: object) -> str:
    """Nombre comparable entre fuentes: sin acentos, puntos ni sufijos.

    ``"Yanic Konan Niederhäuser"`` y ``"T.J. McConnell"`` salen como
    ``"yanic konan niederhauser"`` y ``"tj mcconnell"``.
    """
    decomposed = unicodedata.normalize("NFKD", str(value))
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    letters = re.sub(r"[^a-z ]", "", plain.lower())
    kept = [word for word in letters.split() if word not in NAME_SUFFIXES]
    return " ".join(kept)


def _dated(frame: pd.DataFrame) -> pd.DataFrame:
    """Copia con ``game_date`` como fecha pura, para que el merge empareje."""
    dated = frame.copy()
    dated["game_date"] = pd.to_datetime(dated["game_date"]).dt.normalize()
    return dated


def game_crosswalk(
    espn_games: pd.DataFrame, nba_games: pd.DataFrame
) -> pd.DataFrame:
    """Tabla ``game_id`` (ESPN) → ``nba_game_id`` (NBA Stats).

    Args:
        espn_games: tabla canónica del proyecto (esquema ``GAME_COLUMNS``).
        nba_games: la misma tabla construida desde ``nba_api``, es decir la
            salida de :func:`nba_sh.ingest.nba_api_source.box_scores_to_games`.

    Returns:
        DataFrame con ``game_id`` y ``nba_game_id``, una fila por partido
        emparejado. Los partidos que solo existen en una de las dos fuentes se
        quedan fuera: un puente a medias es peor que no tenerlo.
    """
    if espn_games.empty or nba_games.empty:
        return pd.DataFrame(columns=list(CROSSWALK_COLUMNS))

    left = _dated(espn_games)[[*CROSSWALK_KEY, "game_id"]]
    right = _dated(nba_games)[[*CROSSWALK_KEY, "game_id"]].rename(
        columns={"game_id": "nba_game_id"}
    )
    bridge = left.merge(right, on=list(CROSSWALK_KEY), how="inner")
    bridge["game_id"] = bridge["game_id"].astype(str)
    bridge["nba_game_id"] = bridge["nba_game_id"].astype(str)

    # Un mismo partido emparejado dos veces significaría que la clave no es
    # única (dos juegos del mismo par de equipos el mismo día). No pasa en la
    # NBA, pero si pasara el puente estaría mintiendo: se descarta.
    for column in CROSSWALK_COLUMNS:
        repeated = bridge[column].duplicated(keep=False)
        if repeated.any():
            LOGGER.warning(
                "puente: %d filas con %s repetido, se descartan",
                int(repeated.sum()),
                column,
            )
            bridge = bridge[~repeated]

    unmatched = len(_dated(nba_games)) - len(bridge)
    LOGGER.info(
        "puente: %d partidos emparejados, %d de NBA Stats sin pareja",
        len(bridge),
        max(unmatched, 0),
    )
    return bridge[list(CROSSWALK_COLUMNS)].reset_index(drop=True)


# El box score de jugador llega con dos vestidos: el canónico del proyecto
# (``player_id``, ``player_name``) y el crudo de hoopR (``athlete_id``,
# ``athlete_display_name``). Se aceptan los dos para que el puente sirva igual
# en el pipeline y en un script de análisis sobre el parquet crudo.
PLAYER_ID_COLUMNS: tuple[tuple[str, str], ...] = (
    ("player_id", "player_name"),
    ("athlete_id", "athlete_display_name"),
)


def _player_columns(player_box: pd.DataFrame) -> tuple[str, str]:
    """Par (columna de id, columna de nombre) presente en el frame."""
    for id_column, name_column in PLAYER_ID_COLUMNS:
        if id_column in player_box.columns and name_column in player_box.columns:
            return id_column, name_column
    raise KeyError(
        "el box score de jugador no trae ni (player_id, player_name) ni "
        f"(athlete_id, athlete_display_name): {list(player_box.columns)}"
    )


def name_to_player_id(player_box: pd.DataFrame) -> dict[str, str]:
    """Mapa nombre normalizado → id de jugador de ESPN.

    Se construye con todos los partidos de la temporada, no con el partido en
    cuestión: al ausente no se le busca en el box score del juego que se
    perdió, justamente porque no está ahí.

    Un nombre que apunta a dos ids distintos se descarta. Preferir no saber a
    atribuir los minutos de un jugador a otro.
    """
    if player_box.empty:
        return {}
    id_column, name_column = _player_columns(player_box)
    pairs = player_box[[id_column, name_column]].dropna().copy()
    pairs["key"] = pairs[name_column].map(normalize_name)
    pairs[id_column] = pairs[id_column].astype(str)
    pairs = pairs[pairs["key"] != ""].drop_duplicates(subset=["key", id_column])

    counts = pairs.groupby("key")[id_column].nunique()
    ambiguous = set(counts[counts > 1].index)
    if ambiguous:
        LOGGER.warning(
            "puente: %d nombres ambiguos descartados (%s)",
            len(ambiguous),
            ", ".join(sorted(ambiguous)[:3]),
        )
    usable = pairs[~pairs["key"].isin(ambiguous)]
    return dict(zip(usable["key"], usable[id_column], strict=True))


def to_espn_game_ids(
    nba_game_ids: Sequence[str], crosswalk: pd.DataFrame
) -> list[str]:
    """``nba_game_id`` traducidos a ``game_id`` de ESPN, en orden y sin repetir."""
    if crosswalk.empty:
        return []
    mapping = dict(
        zip(
            crosswalk["nba_game_id"].astype(str),
            crosswalk["game_id"].astype(str),
            strict=True,
        )
    )
    seen: set[str] = set()
    translated: list[str] = []
    for value in nba_game_ids:
        espn_id = mapping.get(str(value))
        if espn_id is None or espn_id in seen:
            continue
        seen.add(espn_id)
        translated.append(espn_id)
    return translated


__all__ = [
    "CROSSWALK_COLUMNS",
    "CROSSWALK_KEY",
    "NAME_SUFFIXES",
    "PLAYER_ID_COLUMNS",
    "game_crosswalk",
    "name_to_player_id",
    "normalize_name",
    "to_espn_game_ids",
]
