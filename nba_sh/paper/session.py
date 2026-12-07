"""Las cuatro operaciones del paper-trading.

**Ninguna envía una apuesta a ningún sitio.** Todo queda en `data/paper/`.

El ciclo de un día, con los horarios de §14.1 de la guía:

    1. ``capture --timing open``   por la mañana, la línea de apertura
    2. ``bet``                     tras el informe de bajas (17:30 ET)
    3. ``capture --timing close``  justo antes del primer tipoff
    4. ``settle``                  al día siguiente, con los resultados

La CLV sale de comparar (3) con la línea que se tomó en (2). Por eso el orden
importa y por eso se guarda qué captura se usó para apostar: sin las dos
puntas no hay CLV, y sin CLV esto no mide nada en menos de una década.

La clave de The Odds API se lee de la variable de entorno ``ODDS_API_KEY`` y
no se escribe nunca, ni en disco ni en los logs.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from nba_sh.betting import BankrollState, BettingEngine, settle_bets
from nba_sh.config import CONFIG, Config
from nba_sh.ingest.espn_odds import fetch_game_odds
from nba_sh.ingest.espn_source import (
    fetch_closing_lines,
    fetch_season,
    fetch_slate,
)
from nba_sh.ingest.odds_source import fetch_odds_payload, payload_to_odds
from nba_sh.paper.ledger import (
    SOURCE_API,
    SOURCE_ESPN_CORE,
    SOURCE_FILE,
    SOURCE_PICKCENTER,
    PaperLedger,
)
from nba_sh.paper.slate import predict_slate
from nba_sh.pipeline import prepare
from nba_sh.schemas import TIMING_CLOSE, TIMING_PREGAME, Dataset
from nba_sh.storage import Storage

LOGGER = logging.getLogger(__name__)

# Las dos fuentes de cierre reconstruido tienen la misma forma de llamada, así
# que se pueden inyectar en los tests sin tocar la red.
CloseFetcher = Callable[[Sequence[str]], pd.DataFrame]

DEFAULT_SNAPSHOT_GLOB = "real_*"
# Más allá de esto, una captura no es un cierre: delata un cron tardío que
# cayó en la jornada siguiente. T-30 de la guía son 0,5 h; 6 da margen a un
# retraso razonable sin tragarse una jornada entera equivocada.
MAX_HOURS_BEFORE_CLOSE = 6.0
# Días que se mira hacia delante cuando la jornada de hoy ya se jugó.
SLATE_LOOKAHEAD_DAYS = 2
MARKET_TIMEZONE = "America/New_York"


@dataclass(frozen=True)
class CaptureResult:
    """Resultado de una captura de cuotas."""

    path: Path
    n_lines: int
    n_games: int
    timing: str
    source: str


@dataclass(frozen=True)
class BetResult:
    """Resultado de una jornada de apuestas de papel."""

    path: Path | None
    n_bets: int
    n_evaluated: int
    game_date: pd.Timestamp
    bankroll: float
    rejections: dict[str, int]


@dataclass(frozen=True)
class SettleResult:
    """Resultado de una liquidación."""

    path: Path | None
    n_settled: int
    n_with_clv: int
    n_still_pending: int


def market_today() -> pd.Timestamp:
    """La fecha de hoy en hora del mercado (ET), sin zona."""
    return pd.Timestamp.now(tz=MARKET_TIMEZONE).normalize().tz_localize(None)


def resolve_slate(
    *, season: str, day: pd.Timestamp | None, allow_roll_forward: bool
) -> tuple[pd.Timestamp, pd.DataFrame]:
    """Jornada a usar, avanzando al día siguiente si la de hoy ya se jugó.

    El cron de GitHub se retrasa horas, y entonces "hoy en hora del mercado"
    es una jornada ya disputada: el paso moría con "no hay jornada el ...".
    Pasó dos veces. Avanzar lo resuelve sin mentir sobre qué día es, porque
    deja dicho en el log cuál eligió.

    No se avanza nunca para el cierre —sería capturar una línea a un día del
    tipoff, que es el otro error ya visto— ni cuando quien llama pide un día
    concreto: si dices el 26, es el 26.

    Returns:
        ``(fecha, jornada)``; la jornada va vacía si no hay partidos sin jugar
        en la ventana mirada.
    """
    start = pd.Timestamp(day) if day is not None else market_today()
    span = SLATE_LOOKAHEAD_DAYS if allow_roll_forward else 0
    empty = None
    for offset in range(span + 1):
        candidate = start + pd.Timedelta(days=offset)
        slate = fetch_slate(candidate, season=season)
        if not slate.empty:
            if offset:
                LOGGER.info(
                    "paper: la jornada del %s ya se jugó; se usa la del %s",
                    start.date(),
                    candidate.date(),
                )
            return candidate, slate
        if empty is None:
            empty = slate
    return start, empty if empty is not None else fetch_slate(start, season=season)


def load_history(*, storage: Storage | None = None, config: Config = CONFIG) -> Dataset:
    """Dataset histórico validado, del snapshot más reciente.

    Raises:
        FileNotFoundError: si no hay ningún snapshot que cargar.
    """
    store = storage or Storage()
    directories = [
        path for path in store.raw_dir.glob(DEFAULT_SNAPSHOT_GLOB) if path.is_dir()
    ]
    if not directories:
        raise FileNotFoundError(
            f"no hay snapshots en {store.raw_dir}; ingiere data real primero"
        )
    # Por fecha de escritura, no por nombre: "real_shots" ordena después de
    # "real_5seasons" alfabéticamente y es más viejo.
    latest = max(directories, key=lambda path: path.stat().st_mtime)
    LOGGER.info("paper: histórico de %s", latest.name)
    return prepare(store.read_snapshot(latest), config=config).dataset


def _game_id_by_teams(games: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Mapa ``(local, visitante) -> game_id`` para casar cuotas con juegos."""
    return {
        (str(row.home_team), str(row.away_team)): str(row.game_id)
        for row in games.itertuples(index=False)
    }


def capture_odds(
    *,
    timing: str,
    season: str,
    day: pd.Timestamp | None = None,
    payload_file: Path | None = None,
    ledger: PaperLedger | None = None,
    bookmaker: str | None = None,
) -> CaptureResult:
    """Captura las cuotas de la jornada y las guarda en el libro.

    Args:
        timing: ``open``, ``t_minus_60`` o ``close``.
        season: etiqueta de temporada para pedir el calendario.
        day: jornada a casar; por defecto hoy en hora del mercado.
        payload_file: JSON guardado en vez de la API (para probar la tubería).
        ledger: libro destino.
        bookmaker: clave del libro concreto; por defecto el primero.

    Returns:
        :class:`CaptureResult` con la ruta escrita.
    """
    book = ledger or PaperLedger()
    target, slate = resolve_slate(
        season=season,
        day=day,
        allow_roll_forward=day is None and timing != TIMING_CLOSE,
    )

    # Una línea capturada después del tipoff no es el cierre, es una línea en
    # vivo: etiquetarla como cierre envenenaría la CLV sin que nada fallara.
    # Se descartan esos partidos y se dice cuántos.
    if timing == TIMING_CLOSE and not slate.empty:
        now = pd.Timestamp.utcnow().tz_localize(None)
        # Y el extremo contrario, que también muerde: un cron que se dispara
        # horas tarde cae en la jornada del día siguiente y guardaría su línea
        # de apertura etiquetada como cierre. Pasó, con una captura a 18 h del
        # tipoff. Se mide contra el primer partido, no contra cada uno, porque
        # lo que delata el error es la jornada entera, no un partido tardío.
        hours_to_first = (
            pd.to_datetime(slate["tipoff_utc"]).min() - now
        ).total_seconds() / 3600.0
        if hours_to_first > MAX_HOURS_BEFORE_CLOSE:
            LOGGER.error(
                "paper: faltan %.1f h para el primer tipoff del %s; a esa "
                "distancia no es un cierre (máximo %.0f h). No se guarda nada: "
                "mira si el cron se disparó tarde y cayó en otra jornada.",
                hours_to_first,
                target.date(),
                MAX_HOURS_BEFORE_CLOSE,
            )
            slate = slate.iloc[0:0]
        started = pd.to_datetime(slate["tipoff_utc"]) <= now
        if started.any():
            LOGGER.warning(
                "paper: %d de %d partidos ya habían empezado; su línea no es "
                "cierre y queda fuera de la captura",
                int(started.sum()),
                len(slate),
            )
            slate = slate[~started].reset_index(drop=True)
        if slate.empty:
            LOGGER.error(
                "paper: la jornada del %s ya está en marcha; no hay cierre que "
                "capturar",
                target.date(),
            )

    if payload_file is not None:
        payload = json.loads(Path(payload_file).read_text(encoding="utf-8"))
        source = SOURCE_FILE
        LOGGER.warning(
            "paper: cuotas desde %s — sirven para probar la tubería, no para "
            "concluir nada",
            payload_file,
        )
    else:
        payload = fetch_odds_payload()
        source = SOURCE_API

    odds = payload_to_odds(
        payload,
        timing=timing,
        bookmaker_key=bookmaker,
        game_id_by_teams=_game_id_by_teams(slate),
    )
    known = set(slate["game_id"].astype(str))
    matched = odds[odds["game_id"].astype(str).isin(known)].reset_index(drop=True)
    if len(matched) < len(odds):
        LOGGER.info(
            "paper: %d líneas descartadas por no casar con la jornada del %s",
            len(odds) - len(matched),
            target.date(),
        )
    path = book.write_odds(matched, timing=timing, source=source)
    return CaptureResult(
        path=path,
        n_lines=len(matched),
        n_games=int(matched["game_id"].nunique()) if not matched.empty else 0,
        timing=timing,
        source=source,
    )


class NothingToReconstructError(ValueError):
    """No quedaba cierre que rescatar, que no es lo mismo que fallar.

    El cuadre llamaba a esto con un ``|| echo "nada que reconstruir: el cierre
    ya estaba capturado"`` detrás, así que el ``ValueError`` de una fuente que
    devolvió vacío salía en el log exactamente igual que el caso bueno. El 1
    de diciembre liquidó ocho apuestas sin CLV y el log decía que todo estaba
    en orden. Separar los dos casos es lo que permite al workflow avisar.
    """


def _only_close(odds: pd.DataFrame) -> pd.DataFrame:
    """Solo las filas de cierre: la core API devuelve también la apertura.

    Guardar una apertura etiquetada como cierre no rompería nada visible y
    envenenaría la CLV de esa apuesta, que es el único número por el que
    existe el libro.
    """
    if odds is None or odds.empty:
        return pd.DataFrame()
    if "timing" not in odds.columns:
        return odds
    return odds[odds["timing"] == TIMING_CLOSE].reset_index(drop=True)


def reconstruct_close(
    *,
    game_ids: Sequence[str] | None = None,
    ledger: PaperLedger | None = None,
    fetch_core: CloseFetcher | None = None,
    fetch_pickcenter: CloseFetcher | None = None,
) -> CaptureResult:
    """Rescata el cierre de partidos ya jugados desde ESPN.

    Sin esto, una captura de cierre que no ocurrió deja esas apuestas sin CLV
    para siempre. Y no ocurrir es lo normal, no la excepción: la guarda de
    :data:`MAX_HOURS_BEFORE_CLOSE` rechaza con razón cualquier captura a más de
    seis horas del primer tipoff, y el cron del cierre llega tarde casi a
    diario —el 1 de diciembre se disparó a doce horas del primer partido—.

    Pregunta primero a la **core API**, que es la que cubre: el pickcenter dejó
    dos temporadas enteras a cero cuando se midió para la ingesta, y devolvió
    cero líneas en el cuadre del 1 de diciembre con los partidos recién
    acabados. Solo si la core API no publica nada se cae al pickcenter, porque
    medido de una fuente peor es mejor que sin medir.

    Lo que se guarde queda marcado con su fuente (``espn-core`` o
    ``espn-pickcenter``): es mercado de verdad, pero no es una captura propia a
    T−30, y el reporte lo dice.

    Args:
        game_ids: partidos a reconstruir; por defecto, los de las apuestas del
            libro que no tienen cierre guardado.
        ledger: libro destino.
        fetch_core: fuente principal; devuelve apertura y cierre. Por defecto
            ``None`` a propósito, no la función: un valor por defecto se liga
            al **definir** la función, así que un ``monkeypatch`` del nombre
            en el módulo no tendría efecto y el test saldría a la red sin que
            nada avisara. Ya pasó con las columnas de features.
        fetch_pickcenter: fuente de reserva, con el mismo cuidado.

    Returns:
        :class:`CaptureResult` con la ruta escrita.

    Raises:
        NothingToReconstructError: si no quedaba ningún partido por rescatar.
        ValueError: si ninguna de las dos fuentes devolvió una línea.
    """
    book = ledger or PaperLedger()
    if game_ids is None:
        placed = pd.concat([book.bets(), book.settled()], ignore_index=True)
        if placed.empty:
            raise NothingToReconstructError("no hay apuestas en el libro")
        # Solo partidos ya jugados. Las apuestas de hoy también están sin
        # cierre, y la core API les publica línea: se guardaría la de horas
        # antes del tipoff etiquetada como cierre, que es la misma CLV
        # envenenada que la guarda de las seis horas evita en la captura. El
        # pickcenter no publicaba nada de un partido por jugar, así que esto no
        # dolía hasta que la core API pasó a ser la fuente principal.
        when = pd.to_datetime(placed.get("game_date"), errors="coerce")
        played = placed[when < market_today()]
        if len(played) < len(placed):
            LOGGER.info(
                "paper: %d apuestas de partidos sin jugar (o sin fecha) quedan "
                "fuera del rescate; su cierre todavía no existe",
                len(placed) - len(played),
            )
        existing = book.odds(timing=TIMING_CLOSE)
        covered = set(existing["game_id"].astype(str)) if not existing.empty else set()
        game_ids = sorted(set(played["game_id"].astype(str)) - covered)
    if not game_ids:
        raise NothingToReconstructError(
            "ningún partido jugado del libro está sin cierre guardado"
        )

    core = fetch_core or fetch_game_odds
    pickcenter = fetch_pickcenter or fetch_closing_lines
    odds = _only_close(core(game_ids))
    source = SOURCE_ESPN_CORE
    if odds.empty:
        LOGGER.warning(
            "paper: la core API no publicó cierre de %d partidos; se prueba el "
            "pickcenter, que cubre menos",
            len(game_ids),
        )
        odds = _only_close(pickcenter(game_ids))
        source = SOURCE_PICKCENTER
    if odds.empty:
        raise ValueError("ESPN no devolvió ninguna línea de cierre")
    path = book.write_odds(odds, timing=TIMING_CLOSE, source=source)
    LOGGER.warning(
        "paper: cierre reconstruido de %d partidos desde %s; no es una captura "
        "propia a T-30 y queda marcado como tal",
        odds["game_id"].nunique(),
        source,
    )
    return CaptureResult(
        path=path,
        n_lines=len(odds),
        n_games=int(odds["game_id"].nunique()),
        timing=TIMING_CLOSE,
        source=source,
    )


def _bankroll_state(ledger: PaperLedger, *, config: Config) -> BankrollState:
    """Bankroll acumulado: el inicial más el P&L de lo ya liquidado."""
    state = BankrollState.start(config=config)
    settled = ledger.settled()
    if settled.empty or "pnl" not in settled.columns:
        return state
    realised = float(pd.to_numeric(settled["pnl"], errors="coerce").fillna(0.0).sum())
    return replace(state, bankroll=state.bankroll + realised)


def place_bets(
    *,
    season: str,
    day: pd.Timestamp | None = None,
    timing: str = TIMING_PREGAME,
    history: Dataset | None = None,
    ledger: PaperLedger | None = None,
    config: Config = CONFIG,
    allow_rebet: bool = False,
) -> BetResult:
    """Corre el modelo sobre la jornada y registra las apuestas de papel.

    Usa la última captura de cuotas del ``timing`` pedido: esa es la línea que
    se "toma", y contra ella se medirá la CLV cuando llegue el cierre.

    Una jornada se apuesta **una vez**. Registrarla dos veces duplica las
    mismas apuestas a líneas distintas y el record y la CLV salen mal: pasó
    con la del 27 de noviembre, apostada a mano a las 04:24 y otra vez por el
    cron a las 23:56, con tres ``bet_id`` repetidos.

    Args:
        season: temporada de la que traer el calendario.
        day: jornada; por defecto, la siguiente con partidos sin jugar.
        timing: timing de la captura que se usa como línea tomada.
        history: dataset histórico ya cargado.
        ledger: libro destino.
        config: configuración del modelo.
        allow_rebet: permite registrar sobre una jornada que ya tiene
            apuestas. Para rehacer algo a mano, nunca en automático.

    Raises:
        ValueError: si no hay jornada, no hay cuotas capturadas, o la jornada
            ya tiene apuestas y no se pide ``allow_rebet``.
    """
    book = ledger or PaperLedger()
    target, slate = resolve_slate(
        season=season, day=day, allow_roll_forward=day is None
    )
    if slate.empty:
        raise ValueError(
            f"no hay jornada sin jugar el {target.date()} ni en los "
            f"{SLATE_LOOKAHEAD_DAYS} días siguientes"
        )

    # Una jornada, un registro. Sin esto un cron que coincide con una corrida
    # manual duplica las mismas apuestas a líneas distintas.
    if not allow_rebet:
        placed = book.bets()
        if not placed.empty:
            same_day = pd.to_datetime(placed["game_date"]) == target
            if same_day.any():
                raise ValueError(
                    f"la jornada del {target.date()} ya tiene "
                    f"{int(same_day.sum())} apuestas registradas; no se "
                    "duplica. Usa allow_rebet si de verdad quieres rehacerla."
                )

    lines = book.latest_odds(timing=timing)
    if not lines.empty:
        lines = lines[
            lines["game_id"].astype(str).isin(set(slate["game_id"].astype(str)))
        ]
    if lines.empty:
        # Decir qué timings SÍ tienen captura: el fallo real fue capturar con
        # `open` y apostar con el defecto `t_minus_60`, y el mensaje viejo no
        # daba ninguna pista de eso.
        available = sorted(
            {
                str(value)
                for value in book.odds()["timing"].dropna().unique()
                if str(value)
            }
        )
        hint = (
            f" Hay capturas de: {', '.join(available)}; usa `--timing` con una "
            "de ellas."
            if available
            else " El libro no tiene ninguna captura: corre `paper capture`."
        )
        raise ValueError(
            f"no hay cuotas capturadas con timing {timing!r} para el "
            f"{target.date()}.{hint}"
        )
    snapshot = str(lines["captured_at"].max())

    indexed = lines.set_index("game_id")
    spread = indexed["spread_home"].reindex(slate["game_id"].astype(str))
    total = indexed["total_line"].reindex(slate["game_id"].astype(str))

    dataset = history if history is not None else load_history(config=config)
    predictions = predict_slate(
        dataset,
        slate,
        spread_home=spread.to_numpy(),
        total_line=total.to_numpy(),
        config=config,
    )

    engine = BettingEngine(config=config, timing=timing)
    # ``compute_candidates`` busca con ``lines.index``: las líneas van
    # indexadas por game_id, no con el índice reseteado.
    result = engine.evaluate(
        predictions,
        indexed,
        state=_bankroll_state(book, config=config),
    )
    # El motivo vacío son las que pasaron el filtro de valor y cayó el límite:
    # no es un descarte del edge y confunde en el log.
    reasons = (
        result.evaluated["rejection_reason"].dropna()
        if not result.evaluated.empty
        else pd.Series(dtype="object")
    )
    rejections = reasons[reasons.astype(str) != ""].value_counts().to_dict()
    # Rehacer una jornada la reemplaza: lo que el run nuevo no vuelve a
    # elegir se retira en la misma escritura.
    moment = pd.Timestamp.now(tz="UTC")
    retired = _retired_by_rebet(book, slate=slate, keep=result.bets, moment=moment)
    to_write = (
        pd.concat([result.bets, retired], ignore_index=True)
        if not retired.empty
        else result.bets
    )
    if not retired.empty:
        LOGGER.info(
            "paper: %d apuestas retiradas al rehacer la jornada del %s",
            len(retired),
            target.date(),
        )
    path = (
        book.write_bets(to_write, odds_snapshot=snapshot, placed_at=moment)
        if not to_write.empty
        else None
    )
    return BetResult(
        path=path,
        n_bets=len(result.bets),
        n_evaluated=len(result.evaluated),
        game_date=target,
        bankroll=result.state.bankroll,
        rejections={str(key): int(value) for key, value in rejections.items()},
    )


REBET_RETIRED = "retirada al rehacer la jornada"
RETIRED_BY_HAND = "retirada a mano"


@dataclass(frozen=True)
class RetireResult:
    """Lo que hizo una retirada a mano."""

    path: Path | None
    retired: tuple[str, ...]
    missing: tuple[str, ...]


def retire_bets(
    bet_ids: Sequence[str],
    *,
    ledger: PaperLedger | None = None,
    reason: str = RETIRED_BY_HAND,
    moment: pd.Timestamp | None = None,
) -> RetireResult:
    """Retira apuestas pendientes por ``bet_id``.

    El mecanismo de retirada ya existía —una fila con ``approved`` en falso y
    ``stake`` a cero deshace una apuesta— pero solo se alcanzaba como efecto
    secundario de rehacer la jornada con ``allow_rebet``. Eso no sirve cuando
    el run nuevo vuelve a elegir el mismo pick: para quitar una apuesta que el
    modelo sigue queriendo, no había ninguna vía.

    La necesidad es real y concreta: el modelo encuentra su mayor EV
    justamente donde está más ciego —en un equipo al que le falta o le vuelve
    un titular que su histórico no ve—, y entonces hay que poder sacar ese
    pick sin tocar los demás de la jornada.

    **Solo retira lo pendiente.** Una apuesta ya liquidada es historial, y el
    historial no se reescribe: sale en ``missing``, no se toca. Lo mismo un
    ``bet_id`` que no existe o que ya estaba retirado, porque ``bets()`` no
    devuelve las retiradas. Preferimos decir qué no se pudo retirar a dar por
    hecho que se retiró.

    Args:
        bet_ids: identificadores a retirar (``{game_id}-{market}-{side}``).
        ledger: libro destino.
        reason: motivo que queda escrito en ``rejection_reason``.
        moment: sello de la retirada; por defecto, ahora.

    Returns:
        :class:`RetireResult` con la ruta escrita, lo retirado y lo que no se
        encontró vivo y pendiente.
    """
    book = ledger or PaperLedger()
    wanted: list[str] = []
    for value in bet_ids:
        key = str(value)
        if key not in wanted:
            wanted.append(key)

    pending = book.pending_bets()
    live = (
        pending[pending["bet_id"].astype(str).isin(wanted)]
        if not pending.empty
        else pending
    )
    found = set(live["bet_id"].astype(str)) if not live.empty else set()
    missing = tuple(key for key in wanted if key not in found)
    if missing:
        LOGGER.warning(
            "retirada: %d sin retirar (no están pendientes o no existen): %s",
            len(missing),
            ", ".join(missing),
        )
    if live.empty:
        return RetireResult(path=None, retired=(), missing=missing)

    stamp = pd.Timestamp(moment or pd.Timestamp.now(tz="UTC"))
    rows = live.assign(
        approved=False,
        stake=0.0,
        rejection_reason=reason,
        logged_at=stamp,
    ).reset_index(drop=True)
    snapshot = (
        str(rows["odds_snapshot"].iloc[0])
        if "odds_snapshot" in rows.columns and not rows.empty
        else ""
    )
    path = book.write_bets(rows, odds_snapshot=snapshot, placed_at=stamp)
    retired = tuple(rows["bet_id"].astype(str))
    LOGGER.info("retirada: %d apuestas retiradas (%s)", len(retired), reason)
    return RetireResult(path=path, retired=retired, missing=missing)


def _retired_by_rebet(
    book: PaperLedger,
    *,
    slate: pd.DataFrame,
    keep: pd.DataFrame,
    moment: pd.Timestamp,
) -> pd.DataFrame:
    """Filas que retiran las apuestas de la jornada que el run nuevo no quiere.

    Rehacer una jornada tiene que **reemplazarla**. Las apuestas que el run
    nuevo vuelve a elegir se sustituyen solas, porque comparten ``bet_id`` y
    ``bets()`` se queda la última. El agujero son las otras: el 2 de diciembre
    de 2026 el run arreglado dejó de elegir MIN −5.5 —su probabilidad se había
    calculado contra la línea de otro partido— y la vieja se quedó viva, con
    el stake más alto de la jornada.

    Solo se retira lo que está pendiente. Una apuesta ya liquidada es
    historial, y el historial no se reescribe.
    """
    pending = book.pending_bets()
    if pending.empty:
        return pd.DataFrame()
    games = set(slate["game_id"].astype(str))
    mine = pending[pending["game_id"].astype(str).isin(games)]
    if mine.empty:
        return pd.DataFrame()
    kept = set(keep["bet_id"]) if not keep.empty else set()
    gone = mine[~mine["bet_id"].isin(kept)]
    if gone.empty:
        return pd.DataFrame()
    return gone.assign(
        approved=False,
        stake=0.0,
        rejection_reason=REBET_RETIRED,
        logged_at=moment,
    ).reset_index(drop=True)


def settle(
    *,
    season: str,
    ledger: PaperLedger | None = None,
    results: pd.DataFrame | None = None,
    resettle: bool = False,
) -> SettleResult:
    """Liquida las apuestas pendientes cuyos partidos ya terminaron.

    La CLV compara la línea tomada con la del cierre guardado. Una apuesta sin
    captura de cierre se liquida con resultado y P&L, pero su CLV queda a NaN:
    es lo honesto, no se inventa.

    Args:
        season: temporada de la que traer resultados.
        ledger: libro de paper-trading.
        results: resultados ya cargados (evita pedir el calendario).
        resettle: vuelve a liquidar también lo ya liquidado. Es lo que hace
            falta cuando el cierre aparece **después** (reconstruido del
            pickcenter, por ejemplo): el libro conserva la liquidación más
            reciente por apuesta, así que repetirla es seguro e idempotente.
    """
    book = ledger or PaperLedger()
    pending = book.bets() if resettle else book.pending_bets()
    if pending.empty:
        return SettleResult(path=None, n_settled=0, n_with_clv=0, n_still_pending=0)

    finished = (results if results is not None else fetch_season(season)).copy()
    finished["actual_margin"] = finished["home_score"] - finished["away_score"]
    finished["actual_total"] = finished["home_score"] + finished["away_score"]
    known = set(finished["game_id"].astype(str))
    ready = pending[pending["game_id"].astype(str).isin(known)]
    if ready.empty:
        return SettleResult(
            path=None, n_settled=0, n_with_clv=0, n_still_pending=len(pending)
        )

    closing = book.latest_odds(timing=TIMING_CLOSE)
    captures = book.odds()
    settled = settle_bets(
        ready,
        finished,
        closing_odds=closing.set_index("game_id") if not closing.empty else None,
        bet_odds=(
            captures.sort_values("captured_at")
            .drop_duplicates(subset=["game_id"], keep="first")
            .set_index("game_id")
            if not captures.empty
            else None
        ),
    )
    path = book.write_settled(settled)
    with_clv = int(pd.to_numeric(settled["clv"], errors="coerce").notna().sum())
    return SettleResult(
        path=path,
        n_settled=len(settled),
        n_with_clv=with_clv,
        n_still_pending=len(pending) - len(ready),
    )


__all__ = [
    "BetResult",
    "CaptureResult",
    "NothingToReconstructError",
    "SettleResult",
    "capture_odds",
    "reconstruct_close",
    "load_history",
    "market_today",
    "resolve_slate",
    "place_bets",
    "settle",
]
