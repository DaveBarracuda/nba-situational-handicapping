"""Disponibilidad **oficial** por partido vía ``nba_api`` (box score en vivo).

Por qué hace falta: la disponibilidad del proyecto se *infiere*. hoopR solo
publica a los jugadores que aparecen en el box score, así que
:func:`nba_sh.ingest.hoopr_source.build_availability` deduce la baja —"estaba
en la rotación y hoy no sale"— y no puede saber **por qué** faltó. Medido
sobre 40 jornadas de 2026-27, el box score oficial trae 386 inactivos que
hoopR no tiene en ninguna fila, y **122 de ellos (el 32%) son relleno de
G-League**: contratos *two-way* y jugadores asignados que no iban a jugar de
todas formas. Contarlos como bajas de rotación es ruido, no información.

El motivo vive en ``notPlayingReason``, y aparece **también en jugadores con
``status`` ACTIVE** (``DND_INJURY``, ``DND_REST``, ``NWT_INJURY``): el que se
vistió y no jugó por lesión falta igual que el que no se vistió. Clasificar
por ``status`` dejaría esos fuera.

Trampa que este módulo tapa: en algunos partidos antiguos el feed en vivo
devuelve 200 con **solo los que se vistieron**, sin la lista de inactivos. No
falla: miente por omisión. El ``0022600001`` de 2026-27 sale con cero
inactivos y el endpoint oficial de NBA Stats dice que hubo siete. Cachear eso
tal cual le enseñaría al modelo que en octubre no se lesionó nadie, que es
peor que no saberlo. Esos partidos se marcan ``NO_DATA`` y sus ausencias
siguen siendo *inferidas*, no confirmadas.

Límite que conviene saber: este endpoint **no existe antes del tip**. Pedir el
box score de un partido que no ha empezado devuelve un cuerpo vacío. Sirve
para entrenar con la verdad de lo que pasó, no para decidir una apuesta de
esta noche; el parte oficial de lesiones previo al partido es otra fuente y
``nba_api`` no lo envuelve.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

import pandas as pd

from nba_sh.ingest.nba_api_bridge import name_to_player_id, normalize_name
from nba_sh.schemas import INJURY_COLUMNS, empty_frame
from nba_sh.teams import is_valid_team, normalize_team

LOGGER = logging.getLogger(__name__)

INACTIVE_COLUMNS: tuple[str, ...] = (
    "nba_game_id",
    "team",
    "person_id",
    "player_name",
    "nba_status",
    "reason",
    "reason_detail",
)
RESOLVED_COLUMNS: tuple[str, ...] = ("game_id", "team", "player_id", "absence_kind")

STATUS_ACTIVE = "ACTIVE"

# Prefijo de los códigos de G-League. Se compara por prefijo y no contra una
# lista cerrada porque la NBA ha ido añadiendo códigos
# (``INACTIVE_GLEAGUE_TWOWAY``, ``INACTIVE_GLEAGUE_ON_ASSIGNMENT``); uno nuevo
# debe clasificarse solo, no colarse como baja de rotación.
GLEAGUE_PREFIX = "INACTIVE_GLEAGUE"
INJURY_TOKEN = "INJURY"

KIND_INJURY = "injury"
KIND_REST = "rest"
KIND_COACH = "coach"
KIND_OTHER = "other"
KIND_NOT_IN_ROTATION = "not_in_rotation"
KIND_PRESENT = "present"
# Marca de "pedido y sin lista de inactivos". No es una baja: es la ausencia
# de dato, y existe para que el caché no vuelva a pedir el mismo partido
# eternamente sin que nadie afirme que ese día no faltó nadie.
COVERAGE_NONE = "NO_DATA"
ABSENCE_KINDS: tuple[str, ...] = (KIND_INJURY, KIND_REST, KIND_COACH, KIND_OTHER)

DEFAULT_TIMEOUT_SECONDS = 30
# cdn.nba.com responde en ~1,2 s. La pausa es cortesía, no necesidad.
DEFAULT_PAUSE_SECONDS = 0.5
COACH_TOKEN = "COACH"
# El descanso programado se separa de la decisión técnica a propósito. Una
# estrella en *load management* falta tanto como una lesionada; un suplente
# que no entra por decisión del entrenador casi no mueve el partido. Meter los
# dos en la misma categoría los pondera igual, que es el error.
REST_TOKEN = "REST"


def _require_live_boxscore():
    """Importa el box score en vivo o explica cómo instalarlo."""
    try:
        from nba_api.live.nba.endpoints import boxscore
    except ImportError as error:  # pragma: no cover - depende del entorno
        raise ImportError("nba_api no está instalado: pip install nba_api") from error
    return boxscore


def classify_absence(status: object, reason: object) -> str:
    """Clasifica una entrada del box score oficial.

    El motivo manda sobre el estado: ``DND_INJURY`` con ``status`` ACTIVE es
    una baja, y ``INACTIVE`` sin motivo también lo es.

    Returns:
        Uno de ``injury``, ``rest``, ``coach``, ``other``,
        ``not_in_rotation`` o ``present``.
    """
    code = "" if reason is None else str(reason).strip().upper()
    if code.startswith(GLEAGUE_PREFIX):
        return KIND_NOT_IN_ROTATION
    if code:
        if INJURY_TOKEN in code:
            return KIND_INJURY
        if REST_TOKEN in code:
            return KIND_REST
        if COACH_TOKEN in code:
            return KIND_COACH
        return KIND_OTHER
    if str(status).strip().upper() != STATUS_ACTIVE:
        return KIND_OTHER
    return KIND_PRESENT


def fetch_game_inactives(
    nba_game_id: str, *, timeout: int = DEFAULT_TIMEOUT_SECONDS
) -> pd.DataFrame:
    """Plantilla no disponible de un partido, tal como la publica la NBA.

    Devuelve el esquema vacío si el partido no ha empezado: el endpoint no
    existe todavía y eso no es un error que deba parar una reingesta.
    """
    boxscore = _require_live_boxscore()
    try:
        game = boxscore.BoxScore(game_id=str(nba_game_id), timeout=timeout).get_dict()[
            "game"
        ]
    except Exception as error:  # noqa: BLE001 - el endpoint falla de muchas formas
        LOGGER.info("sin box score para %s (%s)", nba_game_id, type(error).__name__)
        return empty_frame(INACTIVE_COLUMNS)

    rows: list[dict[str, object]] = []
    listed = 0
    for side in ("homeTeam", "awayTeam"):
        squad = game.get(side) or {}
        tricode = squad.get("teamTricode")
        team = normalize_team(tricode) if is_valid_team(tricode) else None
        if team is None:
            LOGGER.warning("equipo no reconocido en %s: %r", nba_game_id, tricode)
            continue
        for player in squad.get("players") or []:
            listed += 1
            kind = classify_absence(player.get("status"), player.get("notPlayingReason"))
            if kind == KIND_PRESENT:
                continue
            rows.append(
                {
                    "nba_game_id": str(nba_game_id),
                    "team": team,
                    "person_id": str(player.get("personId")),
                    "player_name": str(player.get("name")),
                    "nba_status": str(player.get("status")),
                    "reason": player.get("notPlayingReason"),
                    "reason_detail": (player.get("notPlayingDescription") or "").strip()
                    or None,
                }
            )

    if listed and not rows:
        # Plantillas publicadas pero ni un inactivo. En la NBA eso no pasa:
        # cada equipo lista al menos a sus *two-way*. Es el feed recortado, no
        # un partido con las dos plantillas enteras.
        LOGGER.info(
            "%s: %d jugadores listados y ningún inactivo, se marca %s",
            nba_game_id,
            listed,
            COVERAGE_NONE,
        )
        rows.append(
            {
                "nba_game_id": str(nba_game_id),
                "team": None,
                "person_id": None,
                "player_name": None,
                "nba_status": None,
                "reason": COVERAGE_NONE,
                "reason_detail": None,
            }
        )
    return pd.DataFrame(rows, columns=list(INACTIVE_COLUMNS))


def fetch_inactives(
    nba_game_ids: Sequence[str],
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    pause: float = DEFAULT_PAUSE_SECONDS,
    limit: int | None = None,
) -> pd.DataFrame:
    """Varios partidos, uno por petición.

    Args:
        nba_game_ids: ids de NBA Stats a pedir.
        timeout: timeout por petición.
        pause: espera entre peticiones.
        limit: corta tras este número de partidos. Es lo que mantiene la
            reingesta dentro del límite del job: el histórico son 5.219
            partidos, una petición cada uno, y el caché es incremental, así
            que un tope por pasada lo rellena en varios días sin reventar
            nada.
    """
    wanted = [str(value) for value in nba_game_ids]
    if limit is not None:
        wanted = wanted[:limit]
    frames: list[pd.DataFrame] = []
    for index, game_id in enumerate(wanted):
        frames.append(fetch_game_inactives(game_id, timeout=timeout))
        if pause and index + 1 < len(wanted):
            time.sleep(pause)
    if not frames:
        return empty_frame(INACTIVE_COLUMNS)
    inactives = pd.concat(frames, ignore_index=True)
    LOGGER.info(
        "nba_api: %d no disponibles en %d partidos pedidos",
        len(inactives),
        len(wanted),
    )
    return inactives


def resolve_to_espn(
    inactives: pd.DataFrame, crosswalk: pd.DataFrame, player_box: pd.DataFrame
) -> pd.DataFrame:
    """Traduce los inactivos a las claves del proyecto (ids de ESPN).

    El ausente no está en el box score de ESPN del partido que se perdió, así
    que su ``athlete_id`` se busca por nombre en **toda** la temporada. Lo que
    no se puede traducir se descarta con un aviso: una fila con la clave
    equivocada atribuiría los minutos de un jugador a otro.

    Returns:
        DataFrame con ``game_id`` (ESPN), ``team``, ``player_id`` (ESPN) y
        ``absence_kind``.
    """
    if inactives.empty or crosswalk.empty:
        return empty_frame(RESOLVED_COLUMNS)

    games = dict(
        zip(
            crosswalk["nba_game_id"].astype(str),
            crosswalk["game_id"].astype(str),
            strict=True,
        )
    )
    players = name_to_player_id(player_box)

    # Los centinelas NO_DATA no son filas de jugador: solo dicen que el
    # partido se pidió. Fuera antes de intentar traducir nada.
    real = inactives[inactives["reason"].fillna("") != COVERAGE_NONE]
    real = real.dropna(subset=["person_id", "player_name"])
    if real.empty:
        return empty_frame(RESOLVED_COLUMNS)

    resolved = real.copy()
    resolved["game_id"] = resolved["nba_game_id"].astype(str).map(games)
    resolved["player_id"] = resolved["player_name"].map(
        lambda value: players.get(normalize_name(value))
    )
    resolved["absence_kind"] = [
        classify_absence(status, reason)
        for status, reason in zip(
            resolved["nba_status"], resolved["reason"], strict=True
        )
    ]

    lost_games = int(resolved["game_id"].isna().sum())
    # Un two-way que nunca ha jugado no tiene athlete_id en el box score de la
    # temporada. No se pierde nada: tampoco era una baja de rotación.
    lost_players = int(
        resolved.loc[
            resolved["absence_kind"].isin(ABSENCE_KINDS), "player_id"
        ].isna().sum()
    )
    if lost_games or lost_players:
        LOGGER.info(
            "resolución: %d filas sin partido en el puente, %d bajas sin jugador",
            lost_games,
            lost_players,
        )
    usable = resolved.dropna(subset=["game_id", "player_id"])
    return usable[list(RESOLVED_COLUMNS)].reset_index(drop=True)


def annotate_availability(
    availability: pd.DataFrame, resolved: pd.DataFrame
) -> pd.DataFrame:
    """Añade el motivo oficial a la disponibilidad y quita las falsas bajas.

    Conserva el esquema ``INJURY_COLUMNS`` con una columna ``absence_kind``
    añadida, porque el impacto —minutos y on/off con encogimiento, calculado
    solo con partidos anteriores— lo sigue dando hoopR. Aquí solo se corrige
    *qué* es cada ausencia:

    * ``not_in_rotation`` (two-way, asignado a la G-League) se **elimina**:
      ese jugador no iba a jugar, y su hueco no es una baja;
    * ``unconfirmed`` es la ausencia que el parte oficial no respalda, porque
      el partido todavía no tiene box score o el nombre no se pudo traducir.
      Se **conserva**: borrarla perdería las bajas reales de los partidos sin
      confirmar, que son justo los más recientes.
    """
    if availability.empty:
        return availability
    annotated = availability.copy()
    annotated["game_id"] = annotated["game_id"].astype(str)
    annotated["player_id"] = annotated["player_id"].astype(str)
    if resolved.empty:
        annotated["absence_kind"] = "unconfirmed"
        return annotated

    keys = resolved.copy()
    keys["game_id"] = keys["game_id"].astype(str)
    keys["player_id"] = keys["player_id"].astype(str)
    keys = keys.drop_duplicates(subset=["game_id", "team", "player_id"], keep="last")

    merged = annotated.merge(
        keys, on=["game_id", "team", "player_id"], how="left", validate="m:1"
    )
    merged["absence_kind"] = merged["absence_kind"].fillna("unconfirmed")

    false_absences = merged["absence_kind"] == KIND_NOT_IN_ROTATION
    if false_absences.any():
        LOGGER.info(
            "disponibilidad: %d falsas bajas de G-League eliminadas de %d",
            int(false_absences.sum()),
            len(merged),
        )
    kept = merged[~false_absences].reset_index(drop=True)
    return kept[[*INJURY_COLUMNS, "absence_kind"]]


__all__ = [
    "ABSENCE_KINDS",
    "COVERAGE_NONE",
    "DEFAULT_PAUSE_SECONDS",
    "DEFAULT_TIMEOUT_SECONDS",
    "GLEAGUE_PREFIX",
    "INACTIVE_COLUMNS",
    "KIND_COACH",
    "KIND_INJURY",
    "KIND_NOT_IN_ROTATION",
    "KIND_OTHER",
    "KIND_PRESENT",
    "KIND_REST",
    "REST_TOKEN",
    "RESOLVED_COLUMNS",
    "annotate_availability",
    "classify_absence",
    "fetch_game_inactives",
    "fetch_inactives",
    "resolve_to_espn",
]
