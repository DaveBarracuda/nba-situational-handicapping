"""Tendencias contra la línea: ATS y error del mercado (guía 5.2).

El modelo tenía récord SU de sobra —racha, win%, net rating, suerte en
partidos ajustados— y **nada** contra el spread, porque la tabla de cuotas del
dataset estaba vacía. Con el spread de cierre que ESPN publica dentro del
play-by-play (5.157 de 5.158 partidos) ya se puede.

Dos features, y la segunda importa más que la primera:

    ats_cover   = cubrió la línea (1), push (0.5) o no (0)
    ats_margin  = margen real menos el que marcaba la línea

``ats_cover`` es la tendencia pública, la que vende cualquier catálogo de
trends. ``ats_margin`` es otra cosa: es **el error del mercado** con ese
equipo, con signo y en puntos. Si un equipo lleva +4 de media, el mercado le
ha estado poniendo la línea cuatro puntos por debajo de lo que rinde. Eso no
es una racha, es una medición.

Causalidad: la ventana mira ``shift(1)``, así que el partido de hoy no entra
en su propia media. Y usa el cierre de partidos **ya jugados**, que era
información pública antes de cada uno de ellos.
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
ATS_METRICS = ("ats_cover", "ats_margin")
ATS_COLUMNS = tuple(f"{metric}_last_10" for metric in ATS_METRICS)


def team_ats_results(long_frame: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """Resultado contra la línea de cada equipo-partido.

    Returns:
        ``game_id``, ``team``, ``ats_margin`` (puntos por encima de la línea) y
        ``ats_cover`` (1 cubrió, 0.5 push, 0 no cubrió). Los partidos sin línea
        no aparecen.
    """
    empty = pd.DataFrame(columns=["game_id", "team", *ATS_METRICS])
    if odds is None or odds.empty or long_frame.empty:
        return empty
    closing = odds_at(odds, TIMING_CLOSE)
    if closing.empty or "spread_home" not in closing.columns:
        return empty

    frame = long_frame[["game_id", "team", "is_home", "margin"]].copy()
    frame["game_id"] = frame["game_id"].astype(str)
    frame["spread_home"] = frame["game_id"].map(
        pd.to_numeric(closing["spread_home"], errors="coerce")
    )
    frame = frame.dropna(subset=["spread_home", "margin"])
    if frame.empty:
        return empty

    # La línea desde la perspectiva del equipo. ``spread_home`` es positivo
    # cuando el local NO es favorito, así que el margen que la línea le exige
    # al local es su opuesto, y al visitante el valor tal cual.
    own_line = np.where(
        frame["is_home"].to_numpy(dtype=bool),
        -frame["spread_home"].to_numpy(),
        frame["spread_home"].to_numpy(),
    )
    ats_margin = frame["margin"].to_numpy(dtype=float) - own_line
    return pd.DataFrame(
        {
            "game_id": frame["game_id"].to_numpy(),
            "team": frame["team"].to_numpy(),
            "ats_cover": np.where(
                ats_margin > 0.0, 1.0, np.where(ats_margin < 0.0, 0.0, PUSH_CREDIT)
            ),
            "ats_margin": ats_margin,
        }
    )


def add_ats_features(
    long_frame: pd.DataFrame, odds: pd.DataFrame, *, config: Config = CONFIG
) -> pd.DataFrame:
    """Añade el récord ATS y el error del mercado, rolling y causales.

    Sin histórico de líneas las columnas quedan a 0 y los modelos no las usan,
    igual que el resto de capas opcionales.
    """
    enriched = long_frame.copy()
    results = team_ats_results(long_frame, odds)
    if results.empty:
        for column in ATS_COLUMNS:
            enriched[column] = 0.0
        return enriched

    enriched["game_id"] = enriched["game_id"].astype(str)
    enriched = enriched.merge(results, on=["game_id", "team"], how="left")
    ordered = sorted_by_team(enriched)
    for source in ATS_METRICS:
        ordered[f"{source}_last_10"] = season_weighted_rolling(
            ordered,
            source,
            window=WINDOW,
            min_periods=MIN_PERIODS,
            carryover_weight=config.form.season_carryover_weight,
        )
    ordered = ordered.drop(columns=list(ATS_METRICS))
    for column in ATS_COLUMNS:
        ordered[column] = ordered[column].fillna(0.0)
    LOGGER.info("ats: %d equipo-partido con resultado contra la línea", len(results))
    return restore_order(ordered)


__all__ = [
    "ATS_COLUMNS",
    "ATS_METRICS",
    "MIN_PERIODS",
    "PUSH_CREDIT",
    "WINDOW",
    "add_ats_features",
    "team_ats_results",
]
