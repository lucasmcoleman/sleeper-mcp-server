"""Regression tests for the game-day bugs fixed in job #3014.

These fail on commit af7fd50 and pass on fix/gameday-cache-owner:

1. Matchup caching is driven by the NFL state (current/past/future week),
   not by whether some team already has points. Before the fix, the
   current week before kickoff got the long MATCHUP_FINAL_TTL and a
   finished week with scores got the short MATCHUP_LIVE_TTL (backwards).
2. Draft results are cached for 24 h only when the draft is complete;
   an in-progress draft gets a short TTL. Before the fix every draft got
   LEAGUE_SETTINGS_TTL, freezing live drafts for a day.
3. Rosters with owner_id=None (unclaimed teams) validate and are shown
   as unclaimed instead of vanishing; playoff-bracket payloads parse into
   real entries instead of being dropped by Matchup validation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from sleeper_mcp_server.cache import (
    LEAGUE_SETTINGS_TTL,
    MATCHUP_FINAL_TTL,
    MATCHUP_LIVE_TTL,
)
from sleeper_mcp_server.models import League, Matchup, NflState, Roster, User
from sleeper_mcp_server.sleeper_client import SleeperClient
from sleeper_mcp_server.tools.league_tools import LeagueTools
from sleeper_mcp_server.tools.matchup_tools import MatchupTools


def _league(draft_id="d1"):
    return League.model_validate({
        "league_id": "L1", "name": "Test League", "season": "2026",
        "status": "in_season",
        "settings": {"num_teams": 2, "playoff_teams": 2},
        "roster_positions": ["QB"], "total_rosters": 2, "draft_id": draft_id,
    })


def _matchup(roster_id, points):
    return Matchup.model_validate({
        "matchup_id": 1, "roster_id": roster_id, "points": points,
        "players": [f"p{roster_id}"], "starters": [f"p{roster_id}"],
        "players_points": {f"p{roster_id}": points},
    })


def _matchup_tools(matchups, state):
    client = MagicMock()
    client.get_matchups = AsyncMock(return_value=matchups)
    client.get_league_users = AsyncMock(return_value=[])
    client.get_league_rosters = AsyncMock(return_value=[])
    client.get_nfl_state = AsyncMock(return_value=state)
    cache = MagicMock()
    cache.get.return_value = None
    return MatchupTools(client, cache), cache


# ---------------------------------------------------------------- Fix 1

@pytest.mark.asyncio
async def test_current_week_without_scores_uses_live_ttl_get_matchups():
    # Thursday morning: current week, nobody has scored yet.
    # Must NOT get the 1-hour final TTL.
    tools, cache = _matchup_tools(
        [_matchup(1, 0.0), _matchup(2, 0.0)],
        NflState(season="2026", season_type="regular", week=3),
    )
    await tools.get_matchups("L1", 3)
    cache.set.assert_called_once()
    assert cache.set.call_args[0][2] == MATCHUP_LIVE_TTL


@pytest.mark.asyncio
async def test_past_week_with_scores_uses_final_ttl_get_matchups():
    # Week 3 is long over and has scores: it must get the long final TTL,
    # not the 5-minute live TTL.
    tools, cache = _matchup_tools(
        [_matchup(1, 50.0), _matchup(2, 40.0)],
        NflState(season="2026", season_type="regular", week=10),
    )
    await tools.get_matchups("L1", 3)
    cache.set.assert_called_once()
    assert cache.set.call_args[0][2] == MATCHUP_FINAL_TTL


@pytest.mark.asyncio
async def test_future_week_uses_live_ttl_get_matchups():
    # Future scheduled matchup: live TTL or less, never the final TTL.
    tools, cache = _matchup_tools(
        [_matchup(1, 0.0), _matchup(2, 0.0)],
        NflState(season="2026", season_type="regular", week=3),
    )
    await tools.get_matchups("L1", 5)
    cache.set.assert_called_once()
    assert cache.set.call_args[0][2] <= MATCHUP_LIVE_TTL


@pytest.mark.asyncio
async def test_offseason_uses_final_ttl_get_matchups():
    tools, cache = _matchup_tools(
        [_matchup(1, 0.0), _matchup(2, 0.0)],
        NflState(season="2026", season_type="off", week=0,
                 display_week=1, previous_season="2025"),
    )
    await tools.get_matchups("L1", 3)
    cache.set.assert_called_once()
    assert cache.set.call_args[0][2] == MATCHUP_FINAL_TTL


@pytest.mark.asyncio
async def test_current_week_without_scores_uses_live_ttl_get_matchup_scores():
    tools, cache = _matchup_tools(
        [_matchup(1, 0.0), _matchup(2, 0.0)],
        NflState(season="2026", season_type="regular", week=3),
    )
    await tools.get_matchup_scores("L1", 3)
    cache.set.assert_called_once()
    assert cache.set.call_args[0][2] == MATCHUP_LIVE_TTL


@pytest.mark.asyncio
async def test_past_week_with_scores_uses_final_ttl_get_matchup_scores():
    tools, cache = _matchup_tools(
        [_matchup(1, 50.0), _matchup(2, 40.0)],
        NflState(season="2026", season_type="regular", week=10),
    )
    await tools.get_matchup_scores("L1", 3)
    cache.set.assert_called_once()
    assert cache.set.call_args[0][2] == MATCHUP_FINAL_TTL


# ---------------------------------------------------------------- Fix 2

def _draft_tools(draft_status):
    client = MagicMock()
    client.get_league = AsyncMock(return_value=_league())
    client.get_draft = AsyncMock(return_value={
        "draft_id": "d1", "type": "snake", "status": draft_status,
        "season": "2026", "draft_order": [1, 2],
    })
    client.get_draft_picks = AsyncMock(return_value=[])
    client.get_league_users = AsyncMock(return_value=[])
    client.get_players = AsyncMock(return_value={})
    cache = MagicMock()
    cache.get.return_value = None
    return LeagueTools(client, cache), cache


@pytest.mark.asyncio
async def test_incomplete_draft_not_cached_for_24h():
    tools, cache = _draft_tools("drafting")
    result = await tools.get_league_draft("L1")
    assert result["status"] == "drafting"
    cache.set.assert_called_once()
    ttl = cache.set.call_args[0][2]
    assert ttl <= 60, f"mid-draft TTL {ttl}s would freeze a live draft"


@pytest.mark.asyncio
async def test_complete_draft_keeps_long_ttl():
    tools, cache = _draft_tools("complete")
    result = await tools.get_league_draft("L1")
    assert result["status"] == "complete"
    cache.set.assert_called_once()
    assert cache.set.call_args[0][2] == LEAGUE_SETTINGS_TTL


# ---------------------------------------------------------------- Fix 3

def test_roster_accepts_null_owner_id():
    # Sleeper returns null owner_id for unclaimed teams.
    r = Roster.model_validate({
        "roster_id": 3, "owner_id": None, "league_id": "L1",
        "players": [], "starters": [],
    })
    assert r.owner_id is None


@pytest.mark.asyncio
async def test_unclaimed_roster_shows_as_unclaimed():
    roster = Roster.model_validate({
        "roster_id": 3, "owner_id": None, "league_id": "L1",
        "players": [], "starters": [],
    })
    owned = Roster.model_validate({
        "roster_id": 1, "owner_id": "u1", "league_id": "L1",
        "players": [], "starters": [],
    })
    user = User.model_validate({
        "user_id": "u1", "username": "alice", "display_name": "Alice",
    })
    client = MagicMock()
    client.get_league_rosters = AsyncMock(return_value=[owned, roster])
    client.get_league_users = AsyncMock(return_value=[user])
    client.get_players = AsyncMock(return_value={})
    cache = MagicMock()
    cache.get.return_value = None
    tools = LeagueTools(client, cache)

    result = await tools.get_league_rosters("L1")
    by_id = {r["roster_id"]: r for r in result["rosters"]}
    assert 3 in by_id, "unclaimed roster vanished"
    assert by_id[3]["owner_info"]["display_name"] == "Unclaimed"
    assert by_id[1]["owner_info"]["display_name"] == "Alice"


@pytest.mark.asyncio
async def test_matchups_owner_missing_from_user_list_is_not_unclaimed():
    # A roster with a real owner who is simply absent from the users
    # list must fall back to "User <id>", not "Unclaimed" (nit #2).
    tools, _ = _matchup_tools(
        [_matchup(1, 10.0), _matchup(2, 5.0)],
        NflState(season="2026", season_type="regular", week=3),
    )
    owned = Roster.model_validate({
        "roster_id": 1, "owner_id": "ghost", "league_id": "L1",
        "players": [], "starters": [],
    })
    unowned = Roster.model_validate({
        "roster_id": 2, "owner_id": None, "league_id": "L1",
        "players": [], "starters": [],
    })
    tools.client.get_league_users = AsyncMock(return_value=[
        User.model_validate({
            "user_id": "u1", "username": "alice", "display_name": "Alice",
        })
    ])
    tools.client.get_league_rosters = AsyncMock(return_value=[owned, unowned])
    result = await tools.get_matchups("L1", 3)
    by_id = {t["roster_id"]: t for m in result["matchups"] for t in m["teams"]}
    assert by_id[1]["user_info"]["display_name"] == "User ghost"
    assert by_id[2]["user_info"]["display_name"] == "Unclaimed"


@pytest.mark.asyncio
async def test_matchup_scores_owner_missing_from_user_list_is_not_unclaimed():
    tools, _ = _matchup_tools(
        [_matchup(1, 10.0), _matchup(2, 5.0)],
        NflState(season="2026", season_type="regular", week=3),
    )
    owned = Roster.model_validate({
        "roster_id": 1, "owner_id": "ghost", "league_id": "L1",
        "players": [], "starters": [],
    })
    unowned = Roster.model_validate({
        "roster_id": 2, "owner_id": None, "league_id": "L1",
        "players": [], "starters": [],
    })
    tools.client.get_league_users = AsyncMock(return_value=[
        User.model_validate({
            "user_id": "u1", "username": "alice", "display_name": "Alice",
        })
    ])
    tools.client.get_league_rosters = AsyncMock(return_value=[owned, unowned])
    result = await tools.get_matchup_scores("L1", 3)
    by_id = {s["roster_id"]: s for s in result["scores"]}
    assert by_id[1]["user_info"]["display_name"] == "User ghost"
    assert by_id[2]["user_info"]["display_name"] == "Unclaimed"


# Real winners-bracket payload shape from the live Sleeper API
# (league 305032039294324736, 2018, complete).
WINNERS_BRACKET = [
    {"m": 1, "r": 1, "l": 2, "w": 4, "t1": 4, "t2": 2},
    {"m": 2, "r": 1, "l": 3, "w": 6, "t1": 6, "t2": 3},
    {"m": 3, "r": 2, "l": 1, "w": 4, "t1": 1, "t2": 4,
     "t2_from": {"w": 1}},
    {"m": 4, "r": 3, "l": 0, "w": 1, "t1": 5, "t2": 1,
     "t2_from": {"w": 3}},
]

LOSERS_BRACKET = [
    {"p": 1, "m": 1, "r": 1, "l": 8, "w": 7, "t1": 7, "t2": 8},
]


@pytest.mark.asyncio
async def test_winners_bracket_parses_entries():
    client = SleeperClient()
    client._make_request = AsyncMock(return_value=WINNERS_BRACKET)
    entries = await client.get_winners_bracket("L1")
    assert len(entries) == 4, "bracket entries were dropped by validation"
    assert entries[0].t1 == 4
    assert entries[2].t2_from == {"w": 1}


@pytest.mark.asyncio
async def test_losers_bracket_parses_entries():
    client = SleeperClient()
    client._make_request = AsyncMock(return_value=LOSERS_BRACKET)
    entries = await client.get_losers_bracket("L1")
    assert len(entries) == 1
    assert entries[0].p == 1
    assert entries[0].t2 == 8
