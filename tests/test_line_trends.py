"""Tests de las tendencias contra la línea: ATS (spread) y O/U (total).

Cubre lo que el commit de ATS dejó sin cubrir —no había ni un test de
``features/ats.py``— y lo nuevo del O/U. Lo que se comprueba es lo que puede
invalidar la feature entera: el **signo** del convenio y la **causalidad**.
"""

from __future__ import annotations

import pandas as pd

from nba_sh.features.ats import ATS_COLUMNS, add_ats_features, team_ats_results
from nba_sh.features.long_frame import ORDER_COLUMN
from nba_sh.features.totals_trend import (
    MIN_PERIODS,
    OU_COLUMNS,
    add_ou_features,
    team_ou_results,
)
from nba_sh.schemas import ODDS_COLUMNS, TIMING_CLOSE, TIMING_OPEN

HOME, AWAY = "BOS", "NYK"
SEASON = "2024-25"


def _odds_row(game_id: str, **values: object) -> dict[str, object]:
    """Fila de cuotas completa, con NaN en lo que no interesa al test."""
    row: dict[str, object] = dict.fromkeys(ODDS_COLUMNS, float("nan"))
    row.update({"game_id": game_id, "book": "test", "timing": TIMING_CLOSE})
    row.update(values)
    return row


def _long_frame(games: list[dict[str, object]]) -> pd.DataFrame:
    """Frame largo mínimo: dos filas por partido, local y visitante."""
    rows: list[dict[str, object]] = []
    for index, game in enumerate(games):
        for offset, is_home in enumerate((True, False)):
            scored = float(game["home_score"] if is_home else game["away_score"])  # type: ignore[arg-type]
            against = float(game["away_score"] if is_home else game["home_score"])  # type: ignore[arg-type]
            rows.append(
                {
                    "game_id": str(game["game_id"]),
                    "season": SEASON,
                    "game_date": pd.Timestamp("2025-01-01")
                    + pd.Timedelta(days=index),
                    "team": HOME if is_home else AWAY,
                    "opponent": AWAY if is_home else HOME,
                    "is_home": is_home,
                    "team_score": scored,
                    "opponent_score": against,
                    "margin": scored - against,
                    ORDER_COLUMN: 2 * index + offset,
                }
            )
    return pd.DataFrame(rows)


# --- ATS: signo del convenio ------------------------------------------


def test_ats_margin_counts_points_above_the_line() -> None:
    """Un no favorito de +3 que gana por 9 cubre por 12, y el rival por −12.

    ``spread_home`` es positivo cuando el local NO es favorito, así que la
    línea le exige al local su opuesto: −3. Equivocar este signo invertiría la
    feature sin que ningún otro test lo notara.
    """
    frame = _long_frame([{"game_id": "g1", "home_score": 110, "away_score": 101}])
    odds = pd.DataFrame([_odds_row("g1", spread_home=3.0)])

    results = team_ats_results(frame, odds).set_index("team")

    assert results.loc[HOME, "ats_margin"] == 12.0
    assert results.loc[AWAY, "ats_margin"] == -12.0
    assert results.loc[HOME, "ats_cover"] == 1.0
    assert results.loc[AWAY, "ats_cover"] == 0.0
    # Local y visitante son el mismo partido visto del revés: suman cero.
    assert results["ats_margin"].sum() == 0.0


def test_ats_push_splits_the_credit() -> None:
    """Ganar justo por la línea no es cubrir ni fallar."""
    frame = _long_frame([{"game_id": "g1", "home_score": 110, "away_score": 104}])
    odds = pd.DataFrame([_odds_row("g1", spread_home=-6.0)])

    results = team_ats_results(frame, odds).set_index("team")

    assert results.loc[HOME, "ats_margin"] == 0.0
    assert results.loc[HOME, "ats_cover"] == 0.5
    assert results.loc[AWAY, "ats_cover"] == 0.5


def test_ats_without_lines_leaves_the_columns_at_zero() -> None:
    """Sin histórico de cuotas las features existen y no aportan nada."""
    frame = _long_frame([{"game_id": "g1", "home_score": 110, "away_score": 101}])

    enriched = add_ats_features(frame, pd.DataFrame(columns=list(ODDS_COLUMNS)))

    for column in ATS_COLUMNS:
        assert (enriched[column] == 0.0).all()


def test_ats_ignores_lines_that_are_not_the_close() -> None:
    """Una apertura no es un cierre: el resultado ATS se mide contra el cierre."""
    frame = _long_frame([{"game_id": "g1", "home_score": 110, "away_score": 101}])
    opening = pd.DataFrame([_odds_row("g1", timing=TIMING_OPEN, spread_home=3.0)])

    assert team_ats_results(frame, opening).empty


# --- O/U: signo del convenio ------------------------------------------


def test_ou_margin_counts_points_above_the_total() -> None:
    """211 puntos con un total de 205.5 son 5,5 por encima, para los dos."""
    frame = _long_frame([{"game_id": "g1", "home_score": 110, "away_score": 101}])
    odds = pd.DataFrame([_odds_row("g1", total_line=205.5)])

    results = team_ou_results(frame, odds).set_index("team")

    assert results.loc[HOME, "ou_margin"] == 5.5
    # El total es del partido: los dos equipos comparten el mismo error.
    assert results.loc[AWAY, "ou_margin"] == 5.5
    assert (results["ou_over"] == 1.0).all()


def test_ou_under_and_push() -> None:
    """Por debajo del total es 0, y clavarlo reparte el crédito."""
    frame = _long_frame(
        [
            {"game_id": "g1", "home_score": 100, "away_score": 99},
            {"game_id": "g2", "home_score": 110, "away_score": 101},
        ]
    )
    odds = pd.DataFrame(
        [_odds_row("g1", total_line=210.5), _odds_row("g2", total_line=211.0)]
    )

    results = team_ou_results(frame, odds).set_index("game_id")

    assert (results.loc["g1", "ou_over"] == 0.0).all()
    assert (results.loc["g1", "ou_margin"] == -11.5).all()
    assert (results.loc["g2", "ou_over"] == 0.5).all()
    assert (results.loc["g2", "ou_margin"] == 0.0).all()


def test_ou_without_totals_leaves_the_columns_at_zero() -> None:
    """Sin total en las cuotas, columnas a 0: el pbp no publica totales."""
    frame = _long_frame([{"game_id": "g1", "home_score": 110, "away_score": 101}])
    sin_total = pd.DataFrame([_odds_row("g1", spread_home=-3.0)])

    enriched = add_ou_features(frame, sin_total)

    for column in OU_COLUMNS:
        assert (enriched[column] == 0.0).all()


# --- causalidad, que es lo que hace apostable una feature -------------


def test_the_window_never_sees_its_own_game() -> None:
    """El partido de hoy no entra en su propia media (``shift(1)``).

    Se montan ``MIN_PERIODS`` partidos con 5 puntos de over y uno final con un
    over gigante: su propia media debe seguir siendo 5.
    """
    games: list[dict[str, object]] = [
        {"game_id": f"g{index}", "home_score": 110, "away_score": 100}
        for index in range(MIN_PERIODS + 1)
    ]
    games.append({"game_id": "ultimo", "home_score": 160, "away_score": 150})
    frame = _long_frame(games)
    odds = pd.DataFrame(
        [_odds_row(str(game["game_id"]), total_line=205.0) for game in games]
    )

    enriched = add_ou_features(frame, odds)
    last = enriched[enriched["game_id"] == "ultimo"]

    assert (last["ou_margin_last_10"] == 5.0).all()
    assert (last["ou_over_last_10"] == 1.0).all()
