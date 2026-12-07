"""Tests del puente de ids y de la disponibilidad oficial vía nba_api.

Todo offline: la red se sustituye por dobles. Los dos tests que de verdad
importan son ``test_a_game_without_inactives_is_marked_not_measured`` —la
omisión silenciosa del feed— y ``test_official_availability_degrades``, que
protege el pipeline de que un host caído lo pare.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from nba_sh.ingest import nba_api_availability as availability
from nba_sh.ingest.nba_api_availability import (
    COVERAGE_NONE,
    INACTIVE_COLUMNS,
    KIND_COACH,
    KIND_INJURY,
    KIND_NOT_IN_ROTATION,
    KIND_OTHER,
    KIND_PRESENT,
    KIND_REST,
    annotate_availability,
    classify_absence,
    fetch_game_inactives,
    resolve_to_espn,
)
from nba_sh.ingest.nba_api_bridge import (
    game_crosswalk,
    name_to_player_id,
    normalize_name,
)
from nba_sh.ingest.refresh import official_availability, refresh_inactives
from nba_sh.schemas import INJURY_COLUMNS, STATUS_OUT

# ---------------------------------------------------------------------------
# clasificación de motivos
# ---------------------------------------------------------------------------

# Los códigos salen de la temporada 2026-27 real, no de la documentación: se
# enumeraron sobre 335 partidos para no inventar la taxonomía.
@pytest.mark.parametrize(
    ("status", "reason", "expected"),
    [
        ("INACTIVE", "INACTIVE_INJURY", KIND_INJURY),
        ("INACTIVE", "INACTIVE_GLEAGUE_TWOWAY", KIND_NOT_IN_ROTATION),
        ("INACTIVE", "INACTIVE_GLEAGUE_ON_ASSIGNMENT", KIND_NOT_IN_ROTATION),
        ("INACTIVE", "INACTIVE_COACH", KIND_COACH),
        ("INACTIVE", "INACTIVE_REST", KIND_REST),
        ("INACTIVE", "INACTIVE_NOT_WITH_TEAM", KIND_OTHER),
        ("INACTIVE", "NWT_LEAGUE_SUSPENSION", KIND_OTHER),
        ("INACTIVE", None, KIND_OTHER),
        ("ACTIVE", "DND_INJURY", KIND_INJURY),
        ("ACTIVE", "NWT_INJURY", KIND_INJURY),
        ("ACTIVE", "DND_REST", KIND_REST),
        ("ACTIVE", "DND_COACH", KIND_COACH),
        ("ACTIVE", None, KIND_PRESENT),
    ],
)
def test_classify_absence_covers_the_real_codes(status, reason, expected):
    assert classify_absence(status, reason) == expected


def test_the_reason_outranks_the_status():
    """``DND_INJURY`` con status ACTIVE es una baja: el que se vistió y no
    jugó por lesión falta igual que el que no se vistió. Clasificar por
    ``status`` lo dejaría fuera."""
    assert classify_absence("ACTIVE", "DND_INJURY") == KIND_INJURY
    assert classify_absence("ACTIVE", None) == KIND_PRESENT


def test_an_unknown_gleague_code_is_not_a_rotation_absence():
    """La comparación es por prefijo para que un código nuevo se clasifique
    solo en vez de colarse como baja."""
    assert (
        classify_absence("INACTIVE", "INACTIVE_GLEAGUE_SOMETHING_NEW")
        == KIND_NOT_IN_ROTATION
    )


# ---------------------------------------------------------------------------
# puente de nombres e ids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Yanic Konan Niederhäuser", "yanic konan niederhauser"),
        ("T.J. McConnell", "tj mcconnell"),
        ("Jalen Smith Jr.", "jalen smith"),
        ("Gary Trent II", "gary trent"),
    ],
)
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


def _games(rows):
    return pd.DataFrame(rows, columns=["game_id", "game_date", "home_team", "away_team"])


def test_game_crosswalk_matches_on_date_and_teams():
    espn = _games([("401909452", "2026-12-05", "DET", "BOS")])
    nba = _games([("0022601201", "2026-12-05", "DET", "BOS")])
    bridge = game_crosswalk(espn, nba)
    assert bridge.to_dict("records") == [
        {"game_id": "401909452", "nba_game_id": "0022601201"}
    ]


def test_game_crosswalk_drops_an_ambiguous_match():
    """Dos juegos del mismo par de equipos el mismo día harían del puente una
    mentira. No pasa en la NBA; si pasara, se descarta en vez de adivinar."""
    espn = _games([("1", "2026-12-05", "DET", "BOS")])
    nba = _games(
        [
            ("0022601201", "2026-12-05", "DET", "BOS"),
            ("0022601299", "2026-12-05", "DET", "BOS"),
        ]
    )
    assert game_crosswalk(espn, nba).empty


def test_game_crosswalk_leaves_out_what_only_one_source_has():
    espn = _games(
        [("1", "2026-12-05", "DET", "BOS"), ("2", "2026-12-05", "POR", "MEM")]
    )
    nba = _games([("0022601201", "2026-12-05", "DET", "BOS")])
    assert list(game_crosswalk(espn, nba)["game_id"]) == ["1"]


def test_name_to_player_id_reads_either_schema():
    canonical = pd.DataFrame({"player_id": ["1966"], "player_name": ["LeBron James"]})
    raw = pd.DataFrame({"athlete_id": [1966], "athlete_display_name": ["LeBron James"]})
    assert name_to_player_id(canonical) == {"lebron james": "1966"}
    assert name_to_player_id(raw) == {"lebron james": "1966"}


def test_name_to_player_id_drops_an_ambiguous_name():
    """Preferir no saber a atribuirle los minutos de un jugador a otro."""
    box = pd.DataFrame(
        {"player_id": ["1", "2"], "player_name": ["Jalen Smith", "Jalen Smith"]}
    )
    assert name_to_player_id(box) == {}


def test_name_to_player_id_says_which_columns_it_wanted():
    with pytest.raises(KeyError, match="player_id"):
        name_to_player_id(pd.DataFrame({"nope": [1]}))


# ---------------------------------------------------------------------------
# lectura del box score oficial
# ---------------------------------------------------------------------------


def _fake_boxscore(payload):
    """Doble del endpoint en vivo: devuelve ``payload`` o revienta si es None."""

    class _BoxScore:
        def __init__(self, game_id, timeout=None):
            self.game_id = game_id

        def get_dict(self):
            if payload is None:
                raise ValueError("Expecting value: line 1 column 1 (char 0)")
            return payload

    class _Module:
        BoxScore = _BoxScore

    return _Module


def _squad(tricode, players):
    return {"teamTricode": tricode, "players": players}


def _player(name, person_id, status="ACTIVE", reason=None, detail=None):
    return {
        "name": name,
        "personId": person_id,
        "status": status,
        "notPlayingReason": reason,
        "notPlayingDescription": detail,
    }


def test_fetch_game_inactives_keeps_only_the_absent(monkeypatch):
    payload = {
        "game": {
            "homeTeam": _squad(
                "DET",
                [
                    _player(
                        "Jalen Duren",
                        1,
                        "INACTIVE",
                        "INACTIVE_INJURY",
                        "Right Hamstring Strain",
                    ),
                    _player("Daniss Jenkins", 2),
                ],
            ),
            "awayTeam": _squad("BOS", [_player("Jaylen Brown", 3)]),
        }
    }
    monkeypatch.setattr(
        availability, "_require_live_boxscore", lambda: _fake_boxscore(payload)
    )
    frame = fetch_game_inactives("0022601201")
    assert list(frame.columns) == list(INACTIVE_COLUMNS)
    assert frame["player_name"].tolist() == ["Jalen Duren"]
    assert frame["team"].tolist() == ["DET"]
    assert frame["reason_detail"].tolist() == ["Right Hamstring Strain"]


def test_a_game_without_inactives_is_marked_not_measured(monkeypatch):
    """La trampa que este módulo tapa.

    En algunos partidos el feed devuelve 200 con solo los que se vistieron. No
    falla: miente por omisión. Si eso se cacheara como "no faltó nadie", el
    modelo aprendería que en octubre no se lesionó nadie. Se marca NO_DATA, que
    deja esas ausencias como inferidas y no como confirmadas.
    """
    payload = {
        "game": {
            "homeTeam": _squad("DET", [_player("Jalen Duren", 1)]),
            "awayTeam": _squad("BOS", [_player("Jaylen Brown", 3)]),
        }
    }
    monkeypatch.setattr(
        availability, "_require_live_boxscore", lambda: _fake_boxscore(payload)
    )
    frame = fetch_game_inactives("0022600001")
    assert frame["reason"].tolist() == [COVERAGE_NONE]
    assert frame["person_id"].isna().all()


def test_a_game_before_tipoff_is_empty_not_an_error(monkeypatch):
    """El endpoint no existe antes del tip. Devolver vacío deja que la pasada
    siguiente lo vuelva a pedir; lanzar pararía la reingesta."""
    monkeypatch.setattr(
        availability, "_require_live_boxscore", lambda: _fake_boxscore(None)
    )
    assert fetch_game_inactives("0022601212").empty


# ---------------------------------------------------------------------------
# resolución y anotación
# ---------------------------------------------------------------------------


def _inactives(rows):
    return pd.DataFrame(rows, columns=list(INACTIVE_COLUMNS))


def test_resolve_to_espn_translates_both_keys():
    inactives = _inactives(
        [
            (
                "0022601201",
                "DET",
                "1630595",
                "Cade Cunningham",
                "INACTIVE",
                "INACTIVE_INJURY",
                None,
            )
        ]
    )
    bridge = pd.DataFrame({"game_id": ["401909452"], "nba_game_id": ["0022601201"]})
    box = pd.DataFrame({"player_id": ["4432166"], "player_name": ["Cade Cunningham"]})
    resolved = resolve_to_espn(inactives, bridge, box)
    assert resolved.to_dict("records") == [
        {
            "game_id": "401909452",
            "team": "DET",
            "player_id": "4432166",
            "absence_kind": KIND_INJURY,
        }
    ]


def test_resolve_to_espn_ignores_the_sentinel_rows():
    inactives = _inactives([("0022600001", None, None, None, None, COVERAGE_NONE, None)])
    bridge = pd.DataFrame({"game_id": ["1"], "nba_game_id": ["0022600001"]})
    box = pd.DataFrame({"player_id": ["9"], "player_name": ["Nadie"]})
    assert resolve_to_espn(inactives, bridge, box).empty


def _availability(rows):
    return pd.DataFrame(rows, columns=list(INJURY_COLUMNS))


def _empty_resolved():
    return pd.DataFrame(columns=["game_id", "team", "player_id", "absence_kind"])


def test_annotate_availability_removes_the_false_gleague_absences():
    base = _availability(
        [
            ("401909452", "DET", "4432166", 32.0, 4.0, STATUS_OUT, 6.0),
            ("401909452", "DET", "9999", 11.0, 0.5, STATUS_OUT, 6.0),
        ]
    )
    resolved = pd.DataFrame(
        {
            "game_id": ["401909452", "401909452"],
            "team": ["DET", "DET"],
            "player_id": ["4432166", "9999"],
            "absence_kind": [KIND_INJURY, KIND_NOT_IN_ROTATION],
        }
    )
    kept = annotate_availability(base, resolved)
    assert kept["player_id"].tolist() == ["4432166"]
    assert kept["absence_kind"].tolist() == [KIND_INJURY]


def test_annotate_availability_keeps_what_the_official_list_does_not_cover():
    """Borrar lo no confirmado perdería las bajas reales de los partidos sin
    lista oficial, que son justo los más recientes."""
    base = _availability([("401909452", "DET", "4432166", 32.0, 4.0, STATUS_OUT, 6.0)])
    kept = annotate_availability(base, _empty_resolved())
    assert kept["absence_kind"].tolist() == ["unconfirmed"]


def test_annotate_availability_preserves_the_schema():
    base = _availability([("401909452", "DET", "4432166", 32.0, 4.0, STATUS_OUT, 6.0)])
    kept = annotate_availability(base, _empty_resolved())
    assert list(kept.columns) == [*INJURY_COLUMNS, "absence_kind"]


# ---------------------------------------------------------------------------
# caché incremental y degradado
# ---------------------------------------------------------------------------


def test_refresh_inactives_only_asks_for_what_is_missing(tmp_path: Path):
    cache = tmp_path / "inactives.parquet"
    _inactives(
        [("0022601201", "DET", "1", "Uno", "INACTIVE", "INACTIVE_INJURY", None)]
    ).to_parquet(cache, index=False)

    asked: list[list[str]] = []

    def fetch(pending, *, limit=None):
        asked.append(list(pending))
        return _inactives(
            [("0022601202", "ATL", "2", "Dos", "INACTIVE", "INACTIVE_INJURY", None)]
        )

    grown = refresh_inactives(
        ["0022601201", "0022601202"], cache_path=cache, fetch=fetch, limit=None
    )
    assert asked == [["0022601202"]]
    assert sorted(grown["nba_game_id"].unique()) == ["0022601201", "0022601202"]


def test_refresh_inactives_never_shrinks_the_cache(tmp_path: Path):
    cache = tmp_path / "inactives.parquet"
    before = _inactives(
        [("0022601201", "DET", "1", "Uno", "INACTIVE", "INACTIVE_INJURY", None)]
    )
    before.to_parquet(cache, index=False)
    grown = refresh_inactives(
        ["0022601201", "0022601202"],
        cache_path=cache,
        fetch=lambda pending, limit=None: _inactives([]),
        limit=None,
    )
    assert len(grown) == len(before)


def test_official_availability_degrades(monkeypatch, caplog):
    """Si nba_api no responde, el modelo se queda con la disponibilidad que ya
    usaba. Un dataset sin anotar es peor que con ella; un pipeline que no corre
    es mucho peor que las dos cosas."""
    from nba_sh.ingest import refresh as refresh_module

    base = _availability([("401909452", "DET", "4432166", 32.0, 4.0, STATUS_OUT, 6.0)])
    monkeypatch.setattr(refresh_module, "build_availability", lambda *a, **k: base)

    def explode(*args, **kwargs):
        raise ConnectionError("stats.nba.com no responde")

    monkeypatch.setattr(refresh_module, "fetch_season_box_scores", explode)
    with caplog.at_level("WARNING"):
        out = official_availability(pd.DataFrame(), pd.DataFrame(), ["2026-27"])
    assert out.equals(base)
    assert "nba_api no disponible" in caplog.text
