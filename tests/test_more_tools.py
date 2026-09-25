"""Tests for the new read-only tools (transactions, picks, drafts, brackets,
projections, user drafts, league history, available players).

All JSON under tests/fixtures/ was recorded ONCE from the live public
Sleeper API (league 289646328504385536 / 2018 'Sleeper Friends League',
bracket league 305032039294324736, plus live projections rows) and
trimmed small. These tests make NO live calls: they load fixtures and
AsyncMock the client with them.
"""

import json
from pathlib import Path

import pytest
from unittest.mock import AsyncMock, MagicMock

from sleeper_mcp_server.models import (
    BracketEntry,
    Player,
    TrendingPlayer,
    User,
)
from sleeper_mcp_server.tools.player_tools import PlayerTools
from sleeper_mcp_server.tools.transaction_tools import TransactionTools

FIXTURES = Path(__file__).parent / "fixtures"
LEAGUE_ID = "289646328504385536"
BRACKET_LEAGUE_ID = "305032039294324736"
DRAFT_ID = "289646328508579840"


def load(name):
    return json.loads((FIXTURES / name).read_text())


def fresh_cache():
    cache = MagicMock()
    cache.get.return_value = None
    return cache


# A stable subset of user ids used by the fixtures so team display
# resolution is exercised deterministically.
ROSTER_OWNERS = [
    ("189140835533586432", "lebronfan", "King James"),
    ("457511950237696", "2KSports", "Giant Dolphins"),
    ("667279356739584", "dynastyking", "Dynasty Hours"),
    ("61960473868124160", "kayleeh", "KayleeH"),
    ("720638189125632", "TKO", "Pain Train"),
    ("313952381563858944", "hoosierdoor", "Hoosier Door"),
    ("314278749690396672", "mlopez", "The Mauler"),
    ("31161755661385728", "gocanes", 'Canes Y\'all'),
    ("228297280283734016", "ballers", "Sausage Party"),
    ("76888557872365568", "northpole", "Santa's Squad"),
    ("521611313037312", "dkt", "Dr. Dream"),
    ("3975968863961088", "sunnyD", "Sunshine"),
]


def make_users(user_list=None):
    users = []
    for uid, uname, team in (user_list or ROSTER_OWNERS):
        users.append(
            User.model_validate(
                {
                    "user_id": uid,
                    "username": uname,
                    "display_name": uname.title(),
                    "metadata": {"team_name": team},
                }
            )
        )
    return users


def roster_models(season_key="2018"):
    """Roster models from the trimmed history fixture."""
    from sleeper_mcp_server.models import Roster

    return [Roster.model_validate(r) for r in load("history_rosters.json")[season_key]]


def player_map_fixture():
    """Validate the trimmed recorded catalog, skipping rows that fail
    (mirrors the client's drop-with-warning behavior)."""
    players = {}
    for pid, pdata in load("players_catalog_small.json").items():
        try:
            players[pid] = Player.model_validate(pdata)
        except Exception:
            pass
    return players


# ---------------------------------------------------------------------------
# 1. get_transactions
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_transactions_waivers_faab_and_filters():
    waivers = load("transactions_week4_waivers.json")
    trades = load("transactions_week1_trades.json")
    fa = load("transactions_week16_freeagent.json")
    all_txns = waivers + trades + fa

    client = MagicMock()
    client.get_league_transactions = AsyncMock(return_value=all_txns)
    client.get_league_rosters = AsyncMock(return_value=roster_models())
    client.get_league_users = AsyncMock(return_value=make_users())
    client.get_players = AsyncMock(return_value=player_map_fixture())
    client.get_nfl_state = AsyncMock(
        return_value=MagicMock(season_type="regular", week=1)
    )
    tools = TransactionTools(client, fresh_cache())

    # The mock returns every fixture txn regardless of week; without a
    # type filter all 8 come back.
    result = await tools.get_transactions(LEAGUE_ID, 4)
    assert result["count"] == 8
    waiver = result["transactions"][0]
    assert waiver["type"] == "waiver"
    assert waiver["faab_bid"] == 7
    # names + team display names resolved
    assert waiver["adds"][0]["player_name"] != waiver["adds"][0]["player_id"]
    assert waiver["teams"]  # display names for involved rosters

    # type filter
    only_trades = await tools.get_transactions(LEAGUE_ID, 1, type="trade")
    assert all(t["type"] == "trade" for t in only_trades["transactions"])
    assert only_trades["count"] >= 1

    # roster filter
    by_roster = await tools.get_transactions(LEAGUE_ID, 4, roster_id=1)
    assert all(1 in t["roster_ids"] for t in by_roster["transactions"])

    # invalid type rejected
    bad = await tools.get_transactions(LEAGUE_ID, 1, type="bogus")
    assert "error" in bad


@pytest.mark.asyncio
async def test_get_transactions_ttl_uses_nfl_state():
    client = MagicMock()
    client.get_league_transactions = AsyncMock(return_value=[])
    client.get_league_rosters = AsyncMock(return_value=[])
    client.get_league_users = AsyncMock(return_value=[])
    client.get_players = AsyncMock(return_value={})
    client.get_nfl_state = AsyncMock(
        return_value=MagicMock(season_type="regular", week=10)
    )
    cache = fresh_cache()
    tools = TransactionTools(client, cache)

    # past week -> long (final) TTL
    await tools.get_transactions(LEAGUE_ID, 4)
    ttl_past = cache.set.call_args[0][2]
    assert ttl_past == 3600  # MATCHUP_FINAL_TTL

    # current week -> short (live) TTL
    await tools.get_transactions(LEAGUE_ID, 10)
    ttl_live = cache.set.call_args[0][2]
    assert ttl_live == 300  # MATCHUP_LIVE_TTL


# ---------------------------------------------------------------------------
# 2. get_traded_picks
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_traded_picks_shows_owners_and_teams():
    client = MagicMock()
    client.get_traded_picks = AsyncMock(return_value=load("traded_picks.json"))
    client.get_league_rosters = AsyncMock(return_value=roster_models())
    client.get_league_users = AsyncMock(return_value=make_users())
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_traded_picks(LEAGUE_ID)
    assert result["count"] == 4
    pick = result["traded_picks"][0]
    assert pick["season"] == "2018"
    assert pick["round"] == 6
    # pick of roster 2 now owned by roster 3's owner etc. — display names populated
    assert pick["current_owner_team"].startswith(("Team", "User")) or pick["current_owner_team"]
    assert pick["original_owner_team"] is not None
    # traded_via metadata absent in real 2018 payload -> reported as such
    assert pick["traded_via"] is None
    assert pick["part_of_trade"] is False


# ---------------------------------------------------------------------------
# 3. get_league_drafts / get_draft_traded_picks
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_league_drafts_lists_drafts():
    client = MagicMock()
    client.get_league_drafts = AsyncMock(return_value=load("league_drafts.json"))
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_league_drafts(LEAGUE_ID)
    assert result["count"] == 1
    d = result["drafts"][0]
    assert d["draft_id"] == DRAFT_ID
    assert d["season"] == "2018"
    assert d["status"] == "complete"
    assert d["rounds"] == 15


@pytest.mark.asyncio
async def test_get_draft_traded_picks():
    client = MagicMock()
    client.get_draft_traded_picks = AsyncMock(
        return_value=[{"round": 1, "season": "2018", "roster_id": 1,
                      "owner_id": 2, "previous_owner_id": 1}]
    )
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_draft_traded_picks(DRAFT_ID)
    assert result["count"] == 1
    assert result["traded_picks"][0]["round"] == 1


# ---------------------------------------------------------------------------
# 4. get_playoff_bracket
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_playoff_bracket_winners_with_names_and_advancement():
    entries = [BracketEntry.model_validate(e) for e in load("winners_bracket.json")]
    client = MagicMock()
    client.get_winners_bracket = AsyncMock(return_value=entries)
    client.get_losers_bracket = AsyncMock(return_value=[])
    client.get_league_rosters = AsyncMock(return_value=roster_models())
    client.get_league_users = AsyncMock(return_value=make_users())
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_playoff_bracket(BRACKET_LEAGUE_ID, bracket="winners")
    assert result["count"] == 7
    # winners fixture match 1: t1=roster 4, t2=roster 2, w=4, l=2
    m1 = next(e for e in result["entries"] if e["match"] == 1)
    assert m1["w"] == 4
    assert m1["w_team"] == "KayleeH"        # roster 4's display name from the map
    assert m1["l_team"] == "Giant Dolphins"  # roster 2's display name
    # match 3's t2 advanced from the winner of match 1 (roster 4)
    m3 = next(e for e in result["entries"] if e["match"] == 3)
    assert "winner of match 1" in m3["t2_from"]["readable"]
    assert "KayleeH" in m3["t2_from"]["readable"]

    # invalid bracket rejected
    bad = await tools.get_playoff_bracket(BRACKET_LEAGUE_ID, bracket="finals")
    assert "error" in bad


@pytest.mark.asyncio
async def test_get_playoff_bracket_losers_calls_losers_method():
    entries = [BracketEntry.model_validate(e) for e in load("losers_bracket.json")]
    client = MagicMock()
    client.get_winners_bracket = AsyncMock(return_value=[])
    client.get_losers_bracket = AsyncMock(return_value=entries)
    client.get_league_rosters = AsyncMock(return_value=[])
    client.get_league_users = AsyncMock(return_value=[])
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_playoff_bracket(BRACKET_LEAGUE_ID, bracket="losers")
    client.get_losers_bracket.assert_awaited_once_with(BRACKET_LEAGUE_ID)
    assert result["bracket"] == "losers"
    assert result["count"] == 1


# ---------------------------------------------------------------------------
# 5. get_projections
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_projections_week_resolves_names_and_warns_undocumented():
    rows = load("projections_week.json")
    client = MagicMock()
    client.get_projections = AsyncMock(return_value=rows)
    client.get_season_projections = AsyncMock(return_value=[])
    client.get_players = AsyncMock(return_value=player_map_fixture())
    tools = PlayerTools(client, fresh_cache())

    result = await tools.get_projections(week=3, season="2026")
    assert result["scope"] == "week 3"
    assert result["count"] == len(rows)
    first = result["projections"][0]
    assert first["player_name"] != f"Player {first['player_id']}"
    assert "undocumented" in result["warning"]
    client.get_projections.assert_awaited_once_with("2026", week=3, season_type="regular")


@pytest.mark.asyncio
async def test_get_projections_season_scope_and_default_season():
    rows = load("season_projections.json")
    client = MagicMock()
    client.get_projections = AsyncMock(return_value=[])
    client.get_season_projections = AsyncMock(return_value=rows)
    client.get_players = AsyncMock(return_value=player_map_fixture())
    client.get_nfl_state = AsyncMock(
        return_value=MagicMock(season_type="regular", season="2026", week=3)
    )
    tools = PlayerTools(client, fresh_cache())

    # season omitted with a week -> resolved from NFL state, week-scoped
    by_week = await tools.get_projections(week=3)
    assert by_week["scope"] == "week 3"
    assert by_week["season"] == "2026"

    # season given, no week -> season-scoped
    result = await tools.get_projections(season="2026")
    assert result["scope"] == "season"
    assert result["count"] == len(rows)
    client.get_season_projections.assert_awaited_once()

    # neither week nor season -> error
    empty = await tools.get_projections()
    assert "error" in empty


# ---------------------------------------------------------------------------
# 6. get_user_drafts
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_user_drafts_season_default_via_resolve_default_season():
    drafts = load("user_drafts_2018.json")
    from sleeper_mcp_server.models import NflState

    client = MagicMock()
    client.get_user = AsyncMock(
        return_value=User.model_validate(
            {"user_id": "457511950237696", "username": "2KSports",
             "display_name": "2KSports"}
        )
    )
    client.get_nfl_state = AsyncMock(
        return_value=NflState(season="2019", season_type="off", week=0,
                             display_week=1, previous_season="2018")
    )
    client.get_drafts_for_user = AsyncMock(return_value=drafts)
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_user_drafts("2KSports")
    # offseason fallback resolved season to previous_season
    assert result["season"] == "2018"
    client.get_drafts_for_user.assert_awaited_once_with(
        "457511950237696", "nfl", "2018"
    )
    assert result["count"] == 3


@pytest.mark.asyncio
async def test_get_user_drafts_unknown_user():
    client = MagicMock()
    client.get_user = AsyncMock(return_value=None)
    tools = TransactionTools(client, fresh_cache())
    result = await tools.get_user_drafts("no_such_user")
    assert "error" in result


# ---------------------------------------------------------------------------
# 7. get_league_history
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_league_history_follows_chain_two_seasons():
    leagues_blob = load("history_leagues.json")
    leagues = {
        "289646328504385536": leagues_blob["2018"],
        "198946952535085056": leagues_blob["2017"],
    }
    from sleeper_mcp_server.models import League

    async def fake_get_league(lid):
        raw = leagues.get(lid)
        return League.model_validate(raw) if raw else None

    client = MagicMock()
    client.get_league = AsyncMock(side_effect=fake_get_league)
    client.get_league_rosters = AsyncMock(
        side_effect=lambda lid: roster_models(
            "2018" if lid == LEAGUE_ID else "2017"
        )
    )
    client.get_league_users = AsyncMock(
        side_effect=lambda lid: [
            User.model_validate(u)
            for u in load("history_users.json")[
                "2018" if lid == LEAGUE_ID else "2017"]
        ]
    )
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_league_history(LEAGUE_ID)
    assert result["seasons_covered"] == 2
    s2018 = result["seasons"][0]
    assert s2018["season"] == "2018"
    # champion = best W-L from roster settings (2018 fixture: roster 6 at 11-2)
    assert s2018["champion"]["roster_id"] == 6
    assert s2018["champion"]["wins"] == 11
    assert len(s2018["standings"]) == 12
    # second season is 2017 (chain followed), its champ has 9 wins (roster 1)
    s2017 = result["seasons"][1]
    assert s2017["season"] == "2017"
    assert s2017["champion"]["roster_id"] == 1
    assert s2017["champion"]["wins"] == 9


@pytest.mark.asyncio
async def test_get_league_history_caps_at_ten_hops():
    # Build a 15-league infinite-ish chain; expect exactly 10 seasons.
    from sleeper_mcp_server.models import League

    def league_for(i):
        return League.model_validate(
            {
                "league_id": f"L{i}",
                "name": f"Chain League {i}",
                "season": str(2000 + i),
                "status": "complete",
                "settings": {"num_teams": 2, "playoff_teams": 2},
                "roster_positions": ["QB"],
                "total_rosters": 2,
                "previous_league_id": f"L{i + 1}" if i < 14 else None,
            }
        )

    client = MagicMock()
    client.get_league = AsyncMock(side_effect=lambda lid: league_for(int(lid[1:])))
    client.get_league_rosters = AsyncMock(return_value=[])
    client.get_league_users = AsyncMock(return_value=[])
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_league_history("L0")
    assert result["seasons_covered"] == 10


# ---------------------------------------------------------------------------
# 8. get_available_players
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_available_players_excludes_rostered_ranks_by_trending():
    from sleeper_mcp_server.models import Roster

    active = {}
    for pid, pdata in load("active_players_qb.json").items():
        active[pid] = Player.model_validate(pdata)
    trending = [TrendingPlayer.model_validate(t) for t in load("trending_adds.json")]

    # League fixture rosters include QB '421' (Matthew Stafford) -> must be excluded.
    rostered_qb = "421"
    assert rostered_qb in active
    rosters = [
        Roster.model_validate(
            {
                "roster_id": 1,
                "owner_id": "u1",
                "league_id": LEAGUE_ID,
                "players": [rostered_qb, "19"],
            }
        )
    ]

    client = MagicMock()
    client.get_active_players = AsyncMock(return_value=active)
    client.get_league_rosters = AsyncMock(return_value=rosters)
    client.get_trending_players = AsyncMock(return_value=trending)
    tools = PlayerTools(client, fresh_cache())

    result = await tools.get_available_players(LEAGUE_ID, position="QB", limit=25)
    ids = [p["player_id"] for p in result["players"]]
    assert rostered_qb not in ids
    assert "19" not in ids
    # every returned player is from the active QB fixture set
    assert set(ids) <= set(active)
    # trending-add ranking: any player with trend adds sorts above 0-add players
    counts = [p["trend_adds_24h"] for p in result["players"]]
    assert counts == sorted(counts, reverse=True)
    assert result["total_available"] == len(active) - len(
        set(active) & {rostered_qb, "19"}
    )
    # limit respected
    limited = await tools.get_available_players(LEAGUE_ID, position="QB", limit=2)
    assert limited["count"] == 2

    # bad limit rejected
    bad = await tools.get_available_players(LEAGUE_ID, limit=0)
    assert "error" in bad


# ---------------------------------------------------------------------------
# client-level endpoint wiring (still hermetic: mocks _make_request)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,path_args,expected",
    [
        ("get_league_transactions", ("LG", 4), "/league/LG/transactions/4"),
        ("get_traded_picks", ("LG",), "/league/LG/traded_picks"),
        ("get_league_drafts", ("LG",), "/league/LG/drafts"),
        ("get_draft_traded_picks", ("D1",), "/draft/D1/traded_picks"),
    ],
)
async def test_client_endpoint_paths(method, path_args, expected):
    from sleeper_mcp_server.sleeper_client import SleeperClient

    client = SleeperClient()
    client._make_request = AsyncMock(return_value=[])
    await getattr(client, method)(*path_args)
    args, kwargs = client._make_request.await_args
    assert args[0] == "GET"
    assert args[1] == expected
    await client.close()


@pytest.mark.asyncio
async def test_get_active_players_uses_documented_filters():
    from sleeper_mcp_server.sleeper_client import SleeperClient

    client = SleeperClient()
    client._make_request = AsyncMock(
        return_value={"421": {"player_id": "421", "full_name": "Matthew Stafford",
                             "position": "QB", "team": "LAR", "active": True}}
    )
    players = await client.get_active_players("nfl", position="qb")
    args, kwargs = client._make_request.await_args
    assert args[0] == "GET"
    assert args[1] == "/players/nfl"
    assert kwargs["params"] == {"active": "true", "position": "QB"}
    assert players["421"].full_name == "Matthew Stafford"
    await client.close()
