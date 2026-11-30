"""Tests del histórico de líneas de la core API de ESPN.

El test que importa es el primero: en los campos de **línea** de algunos
libros, ``value`` trae el **precio**. Leerlo metía un 1.952 dentro de
``total_line``, y nada más abajo lo habría detectado — un total de 1,95 es
imposible, pero las features lo habrían promediado sin quejarse.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from nba_sh.config import CONFIG
from nba_sh.ingest.espn_odds import (
    choose_book,
    game_odds_rows,
    is_live,
    merge_odds,
    prefer_odds,
    total_is_plausible,
)
from nba_sh.schemas import ODDS_COLUMNS, TIMING_CLOSE, TIMING_OPEN

GAME = "401705035"


def _display(line: float, price: float) -> dict[str, Any]:
    """Campo anidado al estilo de la fuente.

    ``value`` lleva el decimal del precio y ``alternateDisplayValue`` el número
    que de verdad representa el campo. Así lo publica ESPN BET.
    """
    return {
        "value": price,
        "displayValue": "20/21",
        "alternateDisplayValue": str(line),
        "decimal": price,
        "american": str(line),
    }


def _item(
    *,
    provider: str = "ESPN BET",
    total: float = 213.5,
    spread: float = -7.5,
    open_total: float = 215.5,
    open_spread: float = -5.5,
    with_open: bool = True,
) -> dict[str, Any]:
    """Entrada de ``items`` con la forma que devuelve la core API."""
    item: dict[str, Any] = {
        "provider": {"name": provider},
        "overUnder": total,
        "spread": spread,
        "overOdds": -115.0,
        "underOdds": -105.0,
        "homeTeamOdds": {"moneyLine": -300, "spreadOdds": -115.0},
        "awayTeamOdds": {"moneyLine": 240, "spreadOdds": -105.0},
    }
    if with_open:
        item["open"] = {
            "over": _display(-105, 1.952),
            "under": _display(-115, 1.87),
            "total": _display(open_total, 1.952),
        }
        item["homeTeamOdds"]["open"] = {
            "favorite": True,
            "pointSpread": _display(open_spread, 1.952),
            "spread": _display(-105, 1.952),
            "moneyLine": _display(-200, 1.5),
        }
        item["awayTeamOdds"]["open"] = {
            "pointSpread": _display(open_spread, 1.952),
            "spread": _display(-115, 1.87),
            "moneyLine": _display(170, 2.7),
        }
    return item


def _provider_name(item: Any) -> str:
    """Nombre del libro de una entrada elegida."""
    return str((item["provider"] or {})["name"])


def test_the_opening_line_is_not_the_price_hidden_in_value() -> None:
    """El total y el spread de apertura salen de la línea, no del juice.

    Con ESPN BET, ``open.total.value`` es 1.952 —el decimal de un −105— y la
    línea de verdad, 215.5, solo está en ``alternateDisplayValue``.
    """
    rows = game_odds_rows(GAME, [_item()])
    opening = next(row for row in rows if row["timing"] == TIMING_OPEN)

    assert opening["total_line"] == 215.5
    assert opening["spread_home"] == -5.5
    # Y los precios siguen siendo precios, sin el redondeo de volver del decimal.
    assert opening["over_price"] == -105.0
    assert opening["under_price"] == -115.0
    assert opening["ml_home"] == -200.0
    assert opening["ml_away"] == 170.0


def test_the_closing_row_uses_the_header_fields() -> None:
    """Con el partido jugado, los campos de cabecera ya son el cierre."""
    rows = game_odds_rows(GAME, [_item()])
    closing = next(row for row in rows if row["timing"] == TIMING_CLOSE)

    assert closing["total_line"] == 213.5
    assert closing["spread_home"] == -7.5
    assert closing["ml_home"] == -300.0
    assert closing["book"] == "ESPN BET"
    assert set(closing) == set(ODDS_COLUMNS)


def test_a_book_without_an_opening_block_gives_only_the_close() -> None:
    """No todos los libros publican apertura; eso no invalida su cierre."""
    rows = game_odds_rows(GAME, [_item(with_open=False)])

    assert [row["timing"] for row in rows] == [TIMING_CLOSE]


def test_live_providers_are_thrown_away() -> None:
    """La línea en vivo lleva el resultado a medias dentro.

    Un proveedor en vivo del sondeo daba un total de 255.5 y un spread de
    +32.5 en un partido ya jugado: usarlo sería mirar el marcador.
    """
    assert is_live("ESPN Bet - Live Odds")
    assert is_live("Caesars Sportsbook (New Jersey) - Live Odds")
    assert not is_live("ESPN BET")

    en_vivo = _item(provider="ESPN Bet - Live Odds", total=255.5, spread=32.5)
    assert choose_book([en_vivo]) is None
    assert game_odds_rows(GAME, [en_vivo]) == []


def test_an_impossible_total_is_dropped() -> None:
    """Un libro de 2022-23 publicó un total de 60.0 en un partido."""
    assert not total_is_plausible(60.0)
    assert total_is_plausible(213.5)

    corrupto = _item(provider="Caesars Sportsbook", total=60.0)
    bueno = _item(provider="MGM", total=231.5)

    assert choose_book([corrupto]) is None
    assert _provider_name(choose_book([corrupto, bueno])) == "MGM"


def test_the_book_priority_survives_a_season_change() -> None:
    """Los libros cambian por temporada: 16 en 2022-23, solo ESPN BET en 2024-25.

    La prioridad fija mantiene la definición del total estable; una media
    cambiaría de significado al cambiar de temporada.
    """
    dk = _item(provider="DraftKings", total=210.5)
    espn = _item(provider="ESPN BET", total=213.5)
    otro = _item(provider="Titanbets", total=211.5)

    assert _provider_name(choose_book([espn, otro, dk])) == "DraftKings"
    assert _provider_name(choose_book([otro, espn])) == "ESPN BET"
    # Ningún libro de la lista: se queda con el primero que sirva.
    assert _provider_name(choose_book([otro])) == "Titanbets"


def test_an_unknown_provider_is_not_a_crash() -> None:
    """Una entrada sin proveedor se ignora en vez de romper la descarga."""
    assert choose_book([{"overUnder": 213.5}]) is None
    assert choose_book([]) is None
    assert game_odds_rows(GAME, []) == []


def test_merge_keeps_one_row_per_game_timing_and_book() -> None:
    """Ante un duplicado gana el último, igual que ``odds_at``."""
    viejo = pd.DataFrame(game_odds_rows(GAME, [_item(total=200.5)]))
    nuevo = pd.DataFrame(game_odds_rows(GAME, [_item(total=213.5)]))
    otro_libro = pd.DataFrame(
        game_odds_rows(GAME, [_item(provider="DraftKings", total=214.0)])
    )

    merged = merge_odds([viejo, nuevo, otro_libro])
    closing = merged[merged["timing"] == TIMING_CLOSE].set_index("book")

    assert closing.loc["ESPN BET", "total_line"] == 213.5
    assert closing.loc["DraftKings", "total_line"] == 214.0
    assert list(merged.columns) == list(ODDS_COLUMNS)


def test_merging_nothing_gives_the_empty_schema() -> None:
    """El paquete funciona sin histórico de cuotas."""
    empty = merge_odds([pd.DataFrame(columns=list(ODDS_COLUMNS))])

    assert empty.empty
    assert list(empty.columns) == list(ODDS_COLUMNS)


def test_the_plausibility_window_comes_from_the_config() -> None:
    """Los límites son los de validación, no números sueltos aquí."""
    rules = CONFIG.validation

    assert total_is_plausible(rules.min_total_line)
    assert total_is_plausible(rules.max_total_line)
    assert not total_is_plausible(rules.min_total_line - 0.5)
    assert not total_is_plausible(rules.max_total_line + 0.5)


def test_the_core_api_close_wins_over_the_play_by_play_spread() -> None:
    """Dos cierres del mismo partido con libro distinto son una trampa.

    ``odds_at`` se queda con la última fila, así que si ganaba el cierre del
    play-by-play —que no trae total— las features de O/U salían a cero sin un
    solo aviso. ``prefer_odds`` deja una sola fila por momento.
    """
    core = pd.DataFrame(game_odds_rows(GAME, [_item(total=213.5, spread=-7.5)]))
    pbp = pd.DataFrame(
        [
            {
                **dict.fromkeys(ODDS_COLUMNS, float("nan")),
                "game_id": GAME,
                "book": "espn",
                "timing": TIMING_CLOSE,
                "spread_home": -7.5,
            },
            {
                **dict.fromkeys(ODDS_COLUMNS, float("nan")),
                "game_id": "otro",
                "book": "espn",
                "timing": TIMING_CLOSE,
                "spread_home": 2.5,
            },
        ]
    )

    combined = prefer_odds(core, pbp)
    closing = combined[combined["timing"] == TIMING_CLOSE].set_index("game_id")

    # Un solo cierre por partido, y el que manda trae el total.
    assert len(closing) == 2
    assert closing.loc[GAME, "total_line"] == 213.5
    assert closing.loc[GAME, "book"] == "ESPN BET"
    # Y el partido que la core API no cubre sigue teniendo su spread.
    assert closing.loc["otro", "spread_home"] == 2.5
    # La apertura de la core API no la pisa nadie.
    assert (combined["timing"] == TIMING_OPEN).sum() == 1


def test_preferring_from_nothing_gives_the_empty_schema() -> None:
    """Sin ninguna de las dos fuentes, el esquema vacío."""
    empty = prefer_odds(
        pd.DataFrame(columns=list(ODDS_COLUMNS)),
        pd.DataFrame(columns=list(ODDS_COLUMNS)),
    )

    assert empty.empty
    assert list(empty.columns) == list(ODDS_COLUMNS)
