"""Tests de la retirada a mano de apuestas pendientes.

El mecanismo —``approved`` en falso y ``stake`` a cero— ya existía, pero solo
se alcanzaba rehaciendo la jornada, y eso no sirve para quitar un pick que el
modelo vuelve a elegir. Estos tests fijan las dos reglas que importan: que lo
retirado deja de estar vivo, y que lo que **no** se pudo retirar se dice en
voz alta en vez de darse por hecho.
"""

from __future__ import annotations

from datetime import UTC
from pathlib import Path

import pandas as pd
import pytest

from nba_sh.paper.ledger import PaperLedger
from nba_sh.paper.session import RETIRED_BY_HAND, retire_bets


def _todas_las_filas(ledger: PaperLedger) -> pd.DataFrame:
    """Todo lo escrito, retiradas incluidas: ``bets()`` solo da lo vivo.

    Lee archivo por archivo, como hace el libro: el parquet original trae
    ``rejection_reason`` vacio (float) y el de la retirada lo trae con texto,
    y unificar esquemas de golpe falla.
    """
    archivos = sorted((ledger.root / "bets").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in archivos], ignore_index=True)


PRIMERA = pd.Timestamp("2026-12-07T22:41", tz=UTC)
DESPUES = pd.Timestamp("2026-12-07T23:10", tz=UTC)


def _book(tmp_path: Path) -> PaperLedger:
    ledger = PaperLedger(root=tmp_path)
    bets = pd.DataFrame(
        [
            {
                "bet_id": "401937103-ml-away",
                "game_id": "401937103",
                "market": "ml",
                "side": "away",
                "stake": 156.33,
                "approved": True,
                "logged_at": PRIMERA,
            },
            {
                "bet_id": "401937104-total-over",
                "game_id": "401937104",
                "market": "total",
                "side": "over",
                "stake": 115.37,
                "approved": True,
                "logged_at": PRIMERA,
            },
        ]
    )
    ledger.write_bets(bets, odds_snapshot="snap", placed_at=PRIMERA)
    return ledger


@pytest.mark.unit
def test_a_retired_bet_stops_being_live(tmp_path: Path) -> None:
    ledger = _book(tmp_path)
    result = retire_bets(["401937103-ml-away"], ledger=ledger, moment=DESPUES)

    assert result.retired == ("401937103-ml-away",)
    assert result.missing == ()
    assert ledger.bets()["bet_id"].tolist() == ["401937104-total-over"]


@pytest.mark.unit
def test_retiring_one_leaves_the_rest_alone(tmp_path: Path) -> None:
    """Quitar un pick no puede tocar los demás de la jornada."""
    ledger = _book(tmp_path)
    retire_bets(["401937103-ml-away"], ledger=ledger, moment=DESPUES)

    vivas = ledger.bets()
    assert len(vivas) == 1
    assert vivas.loc[0, "stake"] == pytest.approx(115.37)


@pytest.mark.unit
def test_the_retired_row_records_why(tmp_path: Path) -> None:
    ledger = _book(tmp_path)
    retire_bets(
        ["401937103-ml-away"], ledger=ledger, reason="vuelve Haliburton", moment=DESPUES
    )

    todas = _todas_las_filas(ledger)
    fila = todas[todas["rejection_reason"] == "vuelve Haliburton"]
    assert len(fila) == 1
    assert bool(fila["approved"].iloc[0]) is False
    assert fila["stake"].iloc[0] == pytest.approx(0.0)


@pytest.mark.unit
def test_the_default_reason_is_written(tmp_path: Path) -> None:
    ledger = _book(tmp_path)
    retire_bets(["401937103-ml-away"], ledger=ledger, moment=DESPUES)
    todas = _todas_las_filas(ledger)
    assert RETIRED_BY_HAND in set(todas["rejection_reason"].dropna())


@pytest.mark.unit
def test_an_unknown_bet_id_is_reported_not_swallowed(tmp_path: Path) -> None:
    """Pedir una retirada y no hacerla tiene que verse: el que la pidió cuenta
    con que esa apuesta ya no corre."""
    ledger = _book(tmp_path)
    result = retire_bets(["no-existe"], ledger=ledger, moment=DESPUES)

    assert result.retired == ()
    assert result.missing == ("no-existe",)
    assert result.path is None
    assert len(ledger.bets()) == 2


@pytest.mark.unit
def test_a_settled_bet_is_not_rewritten(tmp_path: Path) -> None:
    """El historial no se reescribe: una apuesta liquidada sale en missing."""
    ledger = _book(tmp_path)
    ledger.write_settled(
        pd.DataFrame([{"bet_id": "401937103-ml-away", "pnl": 149.0, "result": "win"}])
    )
    result = retire_bets(["401937103-ml-away"], ledger=ledger, moment=DESPUES)

    assert result.retired == ()
    assert result.missing == ("401937103-ml-away",)


@pytest.mark.unit
def test_retiring_twice_says_the_second_did_nothing(tmp_path: Path) -> None:
    ledger = _book(tmp_path)
    retire_bets(["401937103-ml-away"], ledger=ledger, moment=DESPUES)
    otra = retire_bets(["401937103-ml-away"], ledger=ledger, moment=DESPUES)

    assert otra.retired == ()
    assert otra.missing == ("401937103-ml-away",)


@pytest.mark.unit
def test_a_repeated_id_is_asked_for_once(tmp_path: Path) -> None:
    ledger = _book(tmp_path)
    result = retire_bets(
        ["401937103-ml-away", "401937103-ml-away"], ledger=ledger, moment=DESPUES
    )
    assert result.retired == ("401937103-ml-away",)


@pytest.mark.unit
def test_partial_success_names_what_was_left(tmp_path: Path) -> None:
    ledger = _book(tmp_path)
    result = retire_bets(
        ["401937103-ml-away", "no-existe"], ledger=ledger, moment=DESPUES
    )
    assert result.retired == ("401937103-ml-away",)
    assert result.missing == ("no-existe",)


@pytest.mark.unit
def test_the_command_fails_when_something_was_not_retired(monkeypatch, tmp_path) -> None:
    """Salir con 0 cuando falta algo haría pasar un paso de CI que no retiró."""
    import argparse

    from nba_sh import cli
    from nba_sh.paper import session as session_mod

    ledger = _book(tmp_path)
    monkeypatch.setattr(
        session_mod,
        "retire_bets",
        lambda ids, **kw: session_mod.RetireResult(
            path=None, retired=(), missing=tuple(ids)
        ),
    )
    args = argparse.Namespace(bet_id=["no-existe"], reason=None)
    assert cli.command_paper_retire(args) == 1
    assert len(ledger.bets()) == 2


@pytest.mark.unit
def test_the_command_succeeds_when_everything_was_retired(monkeypatch, tmp_path) -> None:
    import argparse

    from nba_sh import cli
    from nba_sh.paper import session as session_mod

    _book(tmp_path)
    monkeypatch.setattr(
        session_mod,
        "retire_bets",
        lambda ids, **kw: session_mod.RetireResult(
            path=tmp_path / "x.parquet", retired=tuple(ids), missing=()
        ),
    )
    args = argparse.Namespace(bet_id=["401937103-ml-away"], reason="vuelve Haliburton")
    assert cli.command_paper_retire(args) == 0
