"""Tendencias de over/under: el error del mercado en el total (guía 5.2).

La tercera pata de las tendencias de catálogo. El récord SU ya estaba, el ATS
llegó con el spread del play-by-play y el O/U necesitaba el total de cierre,
que el play-by-play no publica: sale de la core API de ESPN
(:mod:`nba_sh.ingest.espn_odds`).

Dos features, con la misma lógica que :mod:`nba_sh.features.ats`:

    ou_over    = el partido pasó del total (1), empató (0.5) o no (0)
    ou_margin  = puntos del partido menos el total que marcaba la línea

``ou_over`` es la tendencia que vende cualquier catálogo. ``ou_margin`` es la
medición: cuántos puntos se equivocó el mercado al poner el número en los
partidos de ese equipo, con signo. Un +5 de media dice que el mercado le ha
estado poniendo totales cinco puntos cortos.

El total es un mercado del **partido**, no de un equipo, así que las dos filas
de un partido comparten valor; lo que distingue a cada equipo es la media de
sus últimos diez. Y por eso la matriz de totales las agrega **sumando** los
dos equipos, como el resto de sus columnas, en vez de restándolos.

Causalidad: la ventana mira ``shift(1)`` y usa cierres de partidos ya jugados.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from nba_sh.config import CONFIG, Config
from nba_sh.features.long_frame import restore_order, sorted_by_team
from nba_sh.features.windows import season_weighted_rolling
from nba_sh.schemas import TIMING_CLOSE, odds_at

LOGGER = logging.getLogger(__name__)

WINDOW = 10
MIN_PERIODS = 4
PUSH_CREDIT = 0.5
OU_METRICS = ("ou_over", "ou_margin")
OU_COLUMNS = tuple(f"{metric}_last_10" for metric in OU_METRICS)


def team_ou_results(long_frame: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """Resultado contra el total de cada equipo-partido.

    Returns:
        ``game_id``, ``team``, ``ou_margin`` (puntos por encima del total) y
        ``ou_over`` (1 pasó, 0.5 empató, 0 no pasó). Los partidos sin total no
        aparecen.
    """
    empty = pd.DataFrame(columns=["game_id", "team", *OU_METRICS])
    if odds is None or odds.empty or long_frame.empty:
        return empty
    closing = odds_at(odds, TIMING_CLOSE)
    if closing.empty or "total_line" not in closing.columns:
        return empty

    columns = ["game_id", "team", "team_score", "opponent_score"]
    frame = long_frame[columns].copy()
    frame["game_id"] = frame["game_id"].astype(str)
    frame["total_line"] = frame["game_id"].map(
        pd.to_numeric(closing["total_line"], errors="coerce")
    )
    frame = frame.dropna(subset=["total_line", "team_score", "opponent_score"])
    if frame.empty:
        return empty

    scored = frame["team_score"].to_numpy(dtype=float) + frame[
        "opponent_score"
    ].to_numpy(dtype=float)
    ou_margin = scored - frame["total_line"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "game_id": frame["game_id"].to_numpy(),
            "team": frame["team"].to_numpy(),
            "ou_over": np.where(
                ou_margin > 0.0, 1.0, np.where(ou_margin < 0.0, 0.0, PUSH_CREDIT)
            ),
            "ou_margin": ou_margin,
        }
    )


def add_ou_features(
    long_frame: pd.DataFrame, odds: pd.DataFrame, *, config: Config = CONFIG
) -> pd.DataFrame:
    """Añade el récord O/U y el error del mercado en el total, rolling.

    Sin histórico de totales las columnas quedan a 0 y los modelos no las usan,
    igual que el resto de capas opcionales.
    """
    enriched = long_frame.copy()
    results = team_ou_results(long_frame, odds)
    if results.empty:
        for column in OU_COLUMNS:
            enriched[column] = 0.0
        return enriched

    enriched["game_id"] = enriched["game_id"].astype(str)
    enriched = enriched.merge(results, on=["game_id", "team"], how="left")
    ordered = sorted_by_team(enriched)
    for source in OU_METRICS:
        ordered[f"{source}_last_10"] = season_weighted_rolling(
            ordered,
            source,
            window=WINDOW,
            min_periods=MIN_PERIODS,
            carryover_weight=config.form.season_carryover_weight,
        )
    ordered = ordered.drop(columns=list(OU_METRICS))
    for column in OU_COLUMNS:
        ordered[column] = ordered[column].fillna(0.0)
    LOGGER.info("o/u: %d equipo-partido con resultado contra el total", len(results))
    return restore_order(ordered)


__all__ = [
    "MIN_PERIODS",
    "OU_COLUMNS",
    "OU_METRICS",
    "PUSH_CREDIT",
    "WINDOW",
    "add_ou_features",
    "team_ou_results",
]
