"""Histórico de líneas de un libro real: la core API de ESPN (guía 3.1).

El ``summary`` que usa :mod:`nba_sh.ingest.espn_source` sirve para rescatar un
cierre suelto, pero su ``pickcenter`` tiene agujeros enormes hacia atrás: en un
sondeo de 8 partidos por temporada devolvió 8/8 en 2022-23, **0/8 en 2023-24 y
0/8 en 2024-25**, 5/8 en 2025-26 y 8/8 en 2026-27. Dos temporadas completas en
blanco, justo las de validación y test.

La core API (``sports.core.api.espn.com``) sí las tiene, y trae más:

- el **total** de cierre, que el play-by-play no publica — lo único que
  faltaba para las tendencias O/U;
- el total y el spread de **apertura**, así que el movimiento de línea de cada
  partido pasado queda medido;
- el precio de over, under, spread y moneyline en los dos momentos.

Dos avisos que el código respeta:

1. Hay proveedores **en vivo** (``"… - Live Odds"``) con la línea de mitad de
   partido: en un caso, un total de 255.5 y un spread de +32.5. Incluirlos
   sería mirar el resultado. Se descartan por nombre.
2. Los libros disponibles cambian por temporada —16 en 2022-23, solo ESPN BET
   en 2024-25— así que hay una prioridad fija en vez de una media: un promedio
   cambiaría de definición al cambiar de temporada. Entre libros el total
   difiere ≤1 punto, así que la prioridad no sesga nada.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

from nba_sh.config import CONFIG, Config
from nba_sh.odds_utils import decimal_to_american
from nba_sh.schemas import ODDS_COLUMNS, TIMING_CLOSE, TIMING_OPEN, empty_frame

LOGGER = logging.getLogger(__name__)

ODDS_URL = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
    "/events/{game_id}/competitions/{game_id}/odds"
)
USER_AGENT = "nba-sh/1.0"
DEFAULT_TIMEOUT_SECONDS = 30
REQUEST_PAUSE_SECONDS = 0.3
# Un partido pasado no tiene línea en vivo que valga: la de "Live Odds" es la
# de mitad de partido, con el resultado a medias dentro.
LIVE_MARKER = "live odds"
# Orden de preferencia. Cubre las cinco temporadas: DraftKings en 2022-23,
# 2023-24, 2025-26 y 2026-27; ESPN BET es el único libro de 2024-25.
BOOK_PRIORITY: tuple[str, ...] = (
    "DraftKings",
    "ESPN BET",
    "Caesars Sportsbook",
    "BetfairSportsbook",
    "MGM",
    "consensus",
)


def _number(value: object) -> float:
    """Número de la fuente, o NaN si no lo es."""
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")


def _display_number(entry: Mapping[str, Any] | None, key: str) -> float:
    """Número de un campo anidado de apertura, leyendo el campo correcto.

    Trampa de la fuente, y es grave: en los campos de **línea** de algunos
    libros ``value`` trae el **precio**. ESPN BET publica el total de apertura
    como ``{"value": 1.952, "alternateDisplayValue": "215.5"}`` —1.952 es el
    decimal del juice— mientras DraftKings pone 215.0 en los dos sitios. Leer
    ``value`` metía un 1.952 en ``total_line``.

    ``alternateDisplayValue`` es el único campo coherente en los dos: la línea
    en los campos de línea y el americano en los de precio. Así que además de
    arreglar la fuga, quita la conversión decimal→americano y su redondeo
    (1.91 volvía como −109,89 en vez de −110).
    """
    if not isinstance(entry, Mapping):
        return float("nan")
    inner = entry.get(key)
    if not isinstance(inner, Mapping):
        return _number(inner)
    for field_name in ("alternateDisplayValue", "american"):
        parsed = _parse_display(inner.get(field_name))
        if parsed == parsed:
            return parsed
    # Último recurso: el decimal, que en los campos de precio sí es el precio.
    decimal_odds = _number(inner.get("decimal"))
    if decimal_odds > 1.0:
        return float(decimal_to_american(decimal_odds))
    return float("nan")


def _parse_display(value: object) -> float:
    """Número de un texto de la fuente (``"-110"``, ``"+240"``, ``"EVEN"``)."""
    if isinstance(value, int | float):
        return _number(value)
    if not isinstance(value, str):
        return float("nan")
    text = value.strip()
    if not text:
        return float("nan")
    upper = text.upper()
    if upper == "EVEN":
        return 100.0
    if upper in {"PK", "PICK", "PICKEM", "PICK'EM"}:
        return 0.0
    return _number(text.lstrip("+"))


def is_live(provider_name: str) -> bool:
    """¿Es un proveedor de línea en vivo?"""
    return LIVE_MARKER in provider_name.lower()


def total_is_plausible(total: float, *, config: Config = CONFIG) -> bool:
    """¿Cae el total dentro de los límites de la liga?

    Hace falta: un libro de 2022-23 publicó un total de 60.0 en un partido.
    """
    rules = config.validation
    return rules.min_total_line <= total <= rules.max_total_line


def choose_book(
    items: Sequence[Mapping[str, Any]], *, config: Config = CONFIG
) -> Mapping[str, Any] | None:
    """Entrada del libro elegido, o ``None`` si ninguna sirve.

    Descarta los proveedores en vivo y los totales imposibles, aplica
    :data:`BOOK_PRIORITY` y, si no hay ninguno de esos libros, se queda con el
    primero que quede en pie.
    """
    usable: list[tuple[str, Mapping[str, Any]]] = []
    for item in items:
        name = str((item.get("provider") or {}).get("name") or "")
        if not name or is_live(name):
            continue
        total = _number(item.get("overUnder"))
        if total == total and not total_is_plausible(total, config=config):
            continue
        usable.append((name, item))
    if not usable:
        return None
    for preferred in BOOK_PRIORITY:
        for name, item in usable:
            if name == preferred:
                return item
    return usable[0][1]


def _close_row(game_id: str, item: Mapping[str, Any], book: str) -> dict[str, object]:
    """Fila de cierre.

    Con el partido ya jugado los campos de cabecera son el cierre: la core API
    los deja igualados con ``close``.
    """
    home = item.get("homeTeamOdds") or {}
    away = item.get("awayTeamOdds") or {}
    return {
        "game_id": str(game_id),
        "book": book,
        "timing": TIMING_CLOSE,
        "ml_home": _number(home.get("moneyLine")),
        "ml_away": _number(away.get("moneyLine")),
        "spread_home": _number(item.get("spread")),
        "spread_home_price": _number(home.get("spreadOdds")),
        "spread_away_price": _number(away.get("spreadOdds")),
        "total_line": _number(item.get("overUnder")),
        "over_price": _number(item.get("overOdds")),
        "under_price": _number(item.get("underOdds")),
    }


def _open_row(
    game_id: str, item: Mapping[str, Any], book: str
) -> dict[str, object] | None:
    """Fila de apertura, o ``None`` si el libro no la publica.

    Los precios de apertura vienen en decimal, no en americano, y el spread de
    apertura está en ``homeTeamOdds.open.pointSpread``.
    """
    opening = item.get("open")
    home_open = (item.get("homeTeamOdds") or {}).get("open")
    away_open = (item.get("awayTeamOdds") or {}).get("open")
    total = _display_number(opening, "total")
    spread = _display_number(home_open, "pointSpread")
    if total != total and spread != spread:
        return None
    return {
        "game_id": str(game_id),
        "book": book,
        "timing": TIMING_OPEN,
        "ml_home": _display_number(home_open, "moneyLine"),
        "ml_away": _display_number(away_open, "moneyLine"),
        "spread_home": spread,
        "spread_home_price": _display_number(home_open, "spread"),
        "spread_away_price": _display_number(away_open, "spread"),
        "total_line": total,
        "over_price": _display_number(opening, "over"),
        "under_price": _display_number(opening, "under"),
    }


def game_odds_rows(
    game_id: str, items: Sequence[Mapping[str, Any]], *, config: Config = CONFIG
) -> list[dict[str, object]]:
    """Apertura y cierre de un partido, en el esquema canónico de cuotas."""
    item = choose_book(items, config=config)
    if item is None:
        return []
    book = str((item.get("provider") or {}).get("name") or "")
    rows = [_close_row(game_id, item, book)]
    opening = _open_row(game_id, item, book)
    if opening is not None:
        rows.append(opening)
    return rows


def fetch_game_odds(
    game_ids: Sequence[str],
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    pause_seconds: float = REQUEST_PAUSE_SECONDS,
    config: Config = CONFIG,
    on_progress: Callable[[int, int, list[dict[str, object]]], None] | None = None,
) -> pd.DataFrame:
    """Apertura y cierre de cada partido desde la core API de ESPN.

    Una petición por partido: una temporada son ~1.230 llamadas, las cinco
    ~5.158. La pausa por defecto deja la descarga completa en media hora.

    Args:
        game_ids: partidos a pedir (identificadores de ESPN).
        timeout: timeout por petición.
        pause_seconds: pausa entre peticiones.
        config: límites de validación del total.
        on_progress: ``(hechos, total, filas)`` tras cada partido, para ir
            guardando lo descargado y poder reanudar.

    Returns:
        DataFrame con el esquema ``ODDS_COLUMNS``: hasta dos filas por partido
        (``open`` y ``close``). Los partidos sin libro utilizable no aparecen.
    """
    import requests  # import diferido: el paquete funciona sin red

    rows: list[dict[str, object]] = []
    total = len(game_ids)
    for done, game_id in enumerate(game_ids, start=1):
        try:
            response = requests.get(
                ODDS_URL.format(game_id=str(game_id)),
                headers={"User-Agent": USER_AGENT},
                timeout=timeout,
            )
            response.raise_for_status()
            items = response.json().get("items") or []
        except (OSError, ValueError) as error:
            LOGGER.warning("sin cuotas para el juego %s: %s", game_id, error)
            items = []
        game_rows = game_odds_rows(str(game_id), items, config=config)
        if not game_rows:
            LOGGER.warning("el juego %s no tiene libro utilizable", game_id)
        rows.extend(game_rows)
        if on_progress is not None:
            on_progress(done, total, game_rows)
        if pause_seconds:
            time.sleep(pause_seconds)
    if not rows:
        return empty_frame(ODDS_COLUMNS)
    LOGGER.info("espn core: %d filas de cuotas de %d partidos", len(rows), total)
    return pd.DataFrame(rows, columns=list(ODDS_COLUMNS))


def prefer_odds(primary: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
    """Deja **una** fila por ``(game_id, timing)``, la de ``primary`` si existe.

    Hace falta y el motivo es una trampa que ya mordió: el spread del
    play-by-play y el cierre de la core API son dos filas del mismo momento con
    libro distinto, así que :func:`~nba_sh.schemas.odds_at` —que se queda con la
    última— elegía por orden de concatenación. Si ganaba el play-by-play, que no
    trae total, las features de O/U salían **a cero sin un solo aviso**.

    Concatenar no sirve: hay que decidir la fuente de registro. La core API gana
    porque trae spread, total y precios de un libro con nombre; el play-by-play
    solo cubre los partidos que a ella le falten.
    """
    rows = [frame for frame in (primary, fallback) if frame is not None]
    usable = [frame for frame in rows if not frame.empty]
    if not usable:
        return empty_frame(ODDS_COLUMNS)
    for frame in usable:
        frame["game_id"] = frame["game_id"].astype(str)
    joined = pd.concat(usable, ignore_index=True)
    deduped = joined.drop_duplicates(subset=["game_id", "timing"], keep="first")
    return deduped.reset_index(drop=True)[list(ODDS_COLUMNS)]


def merge_odds(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Une tablas de cuotas y deja una fila por ``(game_id, timing, book)``.

    El orden manda: ante un duplicado gana la última, igual que
    :func:`nba_sh.schemas.odds_at`.
    """
    usable = [frame for frame in frames if frame is not None and not frame.empty]
    if not usable:
        return empty_frame(ODDS_COLUMNS)
    joined = pd.concat(usable, ignore_index=True)
    joined["game_id"] = joined["game_id"].astype(str)
    deduped = joined.drop_duplicates(subset=["game_id", "timing", "book"], keep="last")
    return deduped.reset_index(drop=True)[list(ODDS_COLUMNS)]


__all__ = [
    "BOOK_PRIORITY",
    "LIVE_MARKER",
    "ODDS_URL",
    "choose_book",
    "fetch_game_odds",
    "game_odds_rows",
    "is_live",
    "merge_odds",
    "prefer_odds",
    "total_is_plausible",
]
