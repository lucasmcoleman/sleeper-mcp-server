"""Tests for the new read-only tools (transactions, picks, drafts, brackets,
projections, user drafts, league history, available players).

All JSON under tests/fixtures/ was recorded ONCE from the live public
Sleeper API and trimmed small. The league-history and bracket fixtures are
one-league coherent: the 2018 fixtures (leagues, rosters, users, brackets)
all come from league 289646328504385536, and the 2017 fixtures from its
real previous-league 198946952535085056 — no cross-league splicing.
The only non-live fixture data is explicitly labelled 'synthetic' in the
filename or inline. These tests make NO live calls: they load fixtures and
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
LEAGUE_ID = "289646328504385536"          # 2018 'Sleeper Friends League'
PREV_LEAGUE_ID = "198946952535085056"     # its real previous_league_id (2017)
DRAFT_ID = "289646328508579840"


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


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


def users_models(season="2018"):
    """User models recorded live from that season's OWN league
    (2018 -> 289646328504385536, 2017 -> 198946952535085056)."""
    return [User.model_validate(u) for u in load("history_users.json")[season]]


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
# 1b. get_transactions: traded draft picks + FAAB transfers (blocker 5)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_transactions_parses_draft_picks_and_faab():
    """Real payloads have a 'draft_picks' array (no 'trades' key) and
    waiver_budget {sender, receiver, amount}; both must be parsed and
    resolved to team names."""
    txns = load("transactions_trade_draftpicks_faab.json")

    client = MagicMock()
    client.get_league_transactions = AsyncMock(return_value=txns)
    client.get_league_rosters = AsyncMock(return_value=roster_models())
    client.get_league_users = AsyncMock(return_value=make_users())
    client.get_players = AsyncMock(return_value=player_map_fixture())
    client.get_nfl_state = AsyncMock(
        return_value=MagicMock(season_type="regular", week=1)
    )
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_transactions(LEAGUE_ID, 3, type="trade")
    assert result["count"] == 2
    first = result["transactions"][0]
    # draft pick legs resolved with season/round and team names
    legs = first["traded_draft_picks"]
    assert len(legs) == 2
    leg = next(l for l in legs if l["round"] == 5)
    assert leg["season"] == "2019"
    assert leg["original_owner_roster_id"] == 1
    assert leg["original_owner_team"] == "King James"  # roster 1's team
    assert leg["previous_owner_roster_id"] == 1
    assert leg["new_owner_roster_id"] == 2
    assert leg["new_owner_team"] == "Giant Dolphins"   # roster 2's team
    # FAAB transfer resolved to team names on both sides
    wb = first["waiver_budget_changes"]
    assert len(wb) == 1
    assert wb[0]["sender_roster_id"] == 2
    assert wb[0]["sender_team"] == "Giant Dolphins"
    assert wb[0]["receiver_roster_id"] == 3
    assert wb[0]["receiver_team"] == "Dynasty Hours"
    assert wb[0]["amount"] == 55
    # second txn: no FAAB transfer key, has pick with last-hop semantics
    second = result["transactions"][1]
    assert "waiver_budget_changes" not in second
    pick = second["traded_draft_picks"][0]
    assert pick["original_owner_roster_id"] == 2
    assert pick["previous_owner_roster_id"] == 3
    assert pick["new_owner_roster_id"] == 5
    assert pick["new_owner_team"] == "Pain Train"  # roster 5's team


# ---------------------------------------------------------------------------
# 1c. get_transactions: API failures surface as errors, never cached (fix 6)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_transactions_error_is_not_cached():
    from sleeper_mcp_server.sleeper_client import RateLimitError

    client = MagicMock()
    client.get_league_transactions = AsyncMock(
        side_effect=RateLimitError("429", status_code=429, retry_after=30)
    )
    client.get_league_rosters = AsyncMock(return_value=[])
    client.get_league_users = AsyncMock(return_value=[])
    client.get_players = AsyncMock(return_value={})
    client.get_nfl_state = AsyncMock(
        return_value=MagicMock(season_type="regular", week=1)
    )
    cache = fresh_cache()
    tools = TransactionTools(client, cache)

    result = await tools.get_transactions(LEAGUE_ID, 4)
    assert "error" in result
    assert result.get("retry_after") == 30
    # the failed result must NOT be cached
    cache.set.assert_not_called()
    # and it must not masquerade as an empty week
    assert "transactions" not in result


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
    # Fixture pick: roster 2's pick now owned by roster 3.
    # Fix 4: original_owner = roster_id (2), current = owner_id (3),
    # previous = previous_owner_id (2) — NOT previous-as-original.
    assert pick["roster_id"] == 2
    assert pick["original_owner"] == 2
    assert pick["original_owner_team"] == "Giant Dolphins"  # roster 2's team
    assert pick["current_owner"] == 3
    assert pick["current_owner_team"] == "Dynasty Hours"  # roster 3's team
    assert pick["previous_owner"] == 2
    assert pick["previous_owner_team"] == "Giant Dolphins"
    # traded_via metadata absent in real 2018 payload -> reported as such
    assert pick["traded_via"] is None
    assert pick["part_of_trade"] is False


@pytest.mark.asyncio
async def test_get_traded_picks_multi_hop_original_vs_last_hop():
    """Synthetic 2->3->5 chain: original must be 2, not the last hop (3)."""
    picks = [
        {
            "season": "2019",
            "round": 4,
            "roster_id": 2,       # original owner
            "previous_owner_id": 3,  # last hop only (was held by 3)
            "owner_id": 5,       # current holder
        }
    ]
    client = MagicMock()
    client.get_traded_picks = AsyncMock(return_value=picks)
    client.get_league_rosters = AsyncMock(return_value=roster_models())
    client.get_league_users = AsyncMock(return_value=make_users())
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_traded_picks(LEAGUE_ID)
    pick = result["traded_picks"][0]
    assert pick["original_owner"] == 2
    assert pick["original_owner_team"] == "Giant Dolphins"  # roster 2's team
    assert pick["previous_owner"] == 3
    assert pick["previous_owner_team"] == "Dynasty Hours"  # roster 3's team
    assert pick["current_owner"] == 5
    assert pick["current_owner_team"] == "Pain Train"  # roster 5's team
    # Fallbacks resolve via 'Team <roster_id>', never 'User <roster_id>'
    # (a roster id is not a user id).
    assert not any(
        str(v).startswith("User ")
        for v in pick.values()
        if isinstance(v, str)
    )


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
    # winners_bracket.json re-recorded live from LEAGUE_ID itself
    # (one-league coherent with the history fixtures).
    entries = [BracketEntry.model_validate(e) for e in load("winners_bracket.json")]
    client = MagicMock()
    client.get_winners_bracket = AsyncMock(return_value=entries)
    client.get_losers_bracket = AsyncMock(return_value=[])
    client.get_league_rosters = AsyncMock(return_value=roster_models())
    client.get_league_users = AsyncMock(return_value=users_models("2018"))
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_playoff_bracket(LEAGUE_ID, bracket="winners")
    assert result["count"] == 7
    # Recorded match 1: t1=roster 5, t2=roster 1, w=1, l=5
    m1 = next(e for e in result["entries"] if e["match"] == 1)
    assert m1["w"] == 1
    assert m1["w_team"] == "Kamara is the new DJ"   # roster 1's live team name
    assert m1["l_team"] == "tobrepeels"             # roster 5's live team name
    # match 3's t2 advanced from the winner of match 1 (roster 1)
    m3 = next(e for e in result["entries"] if e["match"] == 3)
    assert "winner of match 1" in m3["t2_from"]["readable"]
    assert "Kamara is the new DJ" in m3["t2_from"]["readable"]

    # invalid bracket rejected
    bad = await tools.get_playoff_bracket(LEAGUE_ID, bracket="finals")
    assert "error" in bad


@pytest.mark.asyncio
async def test_get_playoff_bracket_losers_calls_losers_method():
    entries = [BracketEntry.model_validate(e) for e in load("losers_bracket.json")]
    client = MagicMock()
    client.get_winners_bracket = AsyncMock(return_value=[])
    client.get_losers_bracket = AsyncMock(return_value=entries)
    client.get_league_rosters = AsyncMock(return_value=roster_models())
    client.get_league_users = AsyncMock(return_value=users_models("2018"))
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_playoff_bracket(LEAGUE_ID, bracket="losers")
    client.get_losers_bracket.assert_awaited_once_with(LEAGUE_ID)
    assert result["bracket"] == "losers"
    # losers_bracket.json re-recorded from LEAGUE_ID: 7 matches,
    # match 1 won by roster 7 ('Pickle Rick Mahomes').
    assert result["count"] == 7
    lm1 = next(e for e in result["entries"] if e["match"] == 1)
    assert lm1["w"] == 7
    assert lm1["w_team"] == "Pickle Rick Mahomes"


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


@pytest.mark.asyncio
async def test_get_projections_sorts_before_truncating_top_n():
    """Fix 7: truncation happens AFTER sorting so limit=N returns the top N
    by points, not the first N rows in API order."""
    rows = load("projections_week.json")  # fixture order: 0.34, None, 6.87 pts
    client = MagicMock()
    client.get_projections = AsyncMock(return_value=rows)
    client.get_players = AsyncMock(return_value=player_map_fixture())
    tools = PlayerTools(client, fresh_cache())

    result = await tools.get_projections(week=3, season="2026", limit=1)
    assert result["count"] == 1
    # Highest scorer in the fixture is player 11370 (6.87 pts_ppr), which
    # is the LAST row in fixture order — proving sort-then-truncate.
    top = result["projections"][0]
    assert top["player_id"] == "11370"
    assert top["pts_ppr"] == 6.87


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
        LEAGUE_ID: leagues_blob["2018"],
        PREV_LEAGUE_ID: leagues_blob["2017"],
    }
    from sleeper_mcp_server.models import League

    async def fake_get_league(lid):
        raw = leagues.get(lid)
        return League.model_validate(raw) if raw else None

    winners18 = [BracketEntry.model_validate(e) for e in load("winners_bracket.json")]
    winners17 = [
        BracketEntry.model_validate(e) for e in load("winners_bracket_2017.json")
    ]

    async def fake_bracket(lid):
        # Each season gets the bracket recorded from that season's OWN league.
        if lid == LEAGUE_ID:
            return winners18
        if lid == PREV_LEAGUE_ID:
            return winners17
        return []

    client = MagicMock()
    client.get_league = AsyncMock(side_effect=fake_get_league)
    client.get_league_rosters = AsyncMock(
        side_effect=lambda lid: roster_models(
            "2018" if lid == LEAGUE_ID else "2017"
        )
    )
    client.get_league_users = AsyncMock(
        side_effect=lambda lid: users_models(
            "2018" if lid == LEAGUE_ID else "2017"
        )
    )
    client.get_winners_bracket = AsyncMock(side_effect=fake_bracket)
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_league_history(LEAGUE_ID)
    assert result["seasons_covered"] == 2
    s2018 = result["seasons"][0]
    assert s2018["season"] == "2018"

    # Fix 2: standings carry REAL team names, not 'Team N' placeholders.
    teams = {e["roster_id"]: e["team"] for e in s2018["standings"]}
    assert teams[6] == "Bless em 🙏🇨🇱"  # roster 6, 11-2 regular season
    assert all(not t.startswith("Team ") for t in teams.values())

    # Champion = playoff winner per the LIVE-recorded winners bracket of
    # league 289646328504385536: the p=1 final (m=6) has w=6, so roster 6
    # ('Bless em 🙏🇨🇱') won the title — it also holds the best regular-
    # season record in this league. (An earlier comment claiming roster 6
    # "lost the final" came from a different league's bracket and was false.)
    assert s2018["champion"]["roster_id"] == 6
    assert s2018["champion"]["team"] == "Bless em 🙏🇨🇱"
    assert s2018["champion_source"] == "playoff_bracket"
    assert len(s2018["standings"]) == 12

    # Second season is 2017 (chain followed via the real
    # previous_league_id). Its champion comes from THAT league's own
    # re-recorded bracket: the p=1 final (m=6) has w=4 -> roster 4,
    # 'Defending champs'. (history_leagues.json is now verbatim live data:
    # no hand-inserted latest_league_winner_roster_id.)
    s2017 = result["seasons"][1]
    assert s2017["league_id"] == PREV_LEAGUE_ID
    assert s2017["season"] == "2017"
    assert s2017["champion"]["roster_id"] == 4
    assert s2017["champion"]["team"] == "Defending champs"
    assert s2017["champion_source"] == "playoff_bracket"


@pytest.mark.asyncio
async def test_get_league_history_champion_falls_back_to_best_record_labelled():
    """No bracket and no metadata winner -> best record, explicitly labelled."""
    from sleeper_mcp_server.models import League

    lg = League.model_validate(
        {
            "league_id": "NBr",
            "name": "No Playoff Data League",
            "season": "2019",
            "status": "complete",
            "settings": {"num_teams": 2, "playoff_teams": 2},
            "roster_positions": ["QB"],
            "total_rosters": 2,
            "previous_league_id": None,
        }
    )
    from sleeper_mcp_server.models import Roster

    rosters = [
        Roster.model_validate(
            {
                "roster_id": 1,
                "owner_id": "189140835533586432",
                "league_id": "NBr",
                "settings": {"wins": 7, "losses": 6},
            }
        ),
        Roster.model_validate(
            {
                "roster_id": 6,
                "owner_id": "313952381563858944",
                "league_id": "NBr",
                "settings": {"wins": 11, "losses": 2},
            }
        ),
    ]
    client = MagicMock()
    client.get_league = AsyncMock(return_value=lg)
    client.get_league_rosters = AsyncMock(return_value=rosters)
    client.get_league_users = AsyncMock(return_value=make_users())
    client.get_winners_bracket = AsyncMock(return_value=[])
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_league_history("NBr")
    champ = result["seasons"][0]["champion"]
    assert champ["roster_id"] == 6  # best record
    assert "best_regular_season_record" in result["seasons"][0]["champion_source"]


@pytest.mark.asyncio
async def test_get_league_history_metadata_winner_synthetic():
    """SYNTHETIC fixture: this is NOT live league data. Neither of the real
    leagues carries metadata.latest_league_winner_roster_id (verified live:
    the key is absent from 289646328504385536 and 198946952535085056),
    so the league_metadata champion fallback is exercised with a hand-built
    league whose bracket is a real 404 (missing, not transient)."""
    from sleeper_mcp_server.models import League, Roster
    from sleeper_mcp_server.sleeper_client import SleeperAPIError

    lg = League.model_validate(
        {
            "league_id": "SYNTH-META",
            "name": "SYNTHETIC Metadata-Winner League",
            "season": "2016",
            "status": "complete",
            "metadata": {"latest_league_winner_roster_id": 1},
            "settings": {"num_teams": 2, "playoff_teams": 2},
            "roster_positions": ["QB"],
            "total_rosters": 2,
            "previous_league_id": None,
        }
    )
    rosters = [
        Roster.model_validate(
            {
                "roster_id": 1,
                "owner_id": "189140835533586432",
                "league_id": "SYNTH-META",
                "settings": {"wins": 7, "losses": 6},
            }
        ),
        Roster.model_validate(
            {
                "roster_id": 6,
                "owner_id": "313952381563858944",
                "league_id": "SYNTH-META",
                "settings": {"wins": 11, "losses": 2},
            }
        ),
    ]
    client = MagicMock()
    client.get_league = AsyncMock(return_value=lg)
    client.get_league_rosters = AsyncMock(return_value=rosters)
    client.get_league_users = AsyncMock(return_value=make_users())
    # Bracket genuinely missing -> 404 -> the documented fallback path.
    client.get_winners_bracket = AsyncMock(
        side_effect=SleeperAPIError("not found", status_code=404)
    )
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_league_history("SYNTH-META")
    assert result["seasons"][0]["champion"]["roster_id"] == 1
    assert result["seasons"][0]["champion_source"] == "league_metadata"
    # a missing-bracket fallback IS cacheable (it is a settled answer)
    tools.cache.set.assert_called()


@pytest.mark.asyncio
async def test_get_league_history_transient_bracket_error_surfaces_not_cached():
    """A 429 on the bracket call must surface as an error, NOT silently fall
    back to the best-record champion, and must NOT be cached."""
    from sleeper_mcp_server.models import League, Roster
    from sleeper_mcp_server.sleeper_client import SleeperAPIError

    lg = League.model_validate(
        {
            "league_id": "TB",
            "name": "Transient Bracket League",
            "season": "2021",
            "status": "complete",
            "settings": {"num_teams": 2, "playoff_teams": 2},
            "roster_positions": ["QB"],
            "total_rosters": 2,
            "previous_league_id": None,
        }
    )
    rosters = [
        Roster.model_validate(
            {
                "roster_id": 1,
                "owner_id": "189140835533586432",
                "league_id": "TB",
                "settings": {"wins": 7, "losses": 6},
            }
        ),
        Roster.model_validate(
            {
                "roster_id": 6,
                "owner_id": "313952381563858944",
                "league_id": "TB",
                "settings": {"wins": 11, "losses": 2},
            }
        ),
    ]
    cache = fresh_cache()
    client = MagicMock()
    client.get_league = AsyncMock(return_value=lg)
    client.get_league_rosters = AsyncMock(return_value=rosters)
    client.get_league_users = AsyncMock(return_value=make_users())
    client.get_winners_bracket = AsyncMock(
        side_effect=SleeperAPIError(
            "Rate limited", status_code=429, retry_after=30
        )
    )
    tools = TransactionTools(client, cache)

    result = await tools.get_league_history("TB")
    # Error surfaced, with retry_after — not a silently-wrong champion.
    assert "error" in result
    assert "Rate limited" in result["error"]
    assert result["retry_after"] == 30
    assert "seasons" not in result
    # nothing cached for this key
    cache.set.assert_not_called()


@pytest.mark.asyncio
async def test_get_league_history_5xx_bracket_error_surfaces_not_cached():
    """Same contract for a 5xx (also transient)."""
    from sleeper_mcp_server.models import League
    from sleeper_mcp_server.sleeper_client import SleeperAPIError

    lg = League.model_validate(
        {
            "league_id": "TB5",
            "name": "Server Error Bracket League",
            "season": "2022",
            "status": "complete",
            "settings": {"num_teams": 2, "playoff_teams": 2},
            "roster_positions": ["QB"],
            "total_rosters": 2,
            "previous_league_id": None,
        }
    )
    cache = fresh_cache()
    client = MagicMock()
    client.get_league = AsyncMock(return_value=lg)
    client.get_league_rosters = AsyncMock(return_value=[])
    client.get_league_users = AsyncMock(return_value=[])
    client.get_winners_bracket = AsyncMock(
        side_effect=SleeperAPIError("Server error 502 after retries", status_code=502)
    )
    tools = TransactionTools(client, cache)

    result = await tools.get_league_history("TB5")
    assert "error" in result
    assert "502" in result["error"]
    cache.set.assert_not_called()


@pytest.mark.asyncio
async def test_get_league_history_stops_gracefully_on_mid_chain_404():
    """A 404 at hop 2 returns season 1 instead of erroring the whole call."""
    from sleeper_mcp_server.models import League
    from sleeper_mcp_server.sleeper_client import SleeperAPIError

    lg = League.model_validate(
        {
            "league_id": "GOOD",
            "name": "Good League",
            "season": "2020",
            "status": "complete",
            "settings": {"num_teams": 2, "playoff_teams": 2},
            "roster_positions": ["QB"],
            "total_rosters": 2,
            "previous_league_id": "DEAD",
        }
    )

    async def rosters_for(lid):
        if lid == "DEAD":
            raise SleeperAPIError("not found", status_code=404)
        return []

    client = MagicMock()
    client.get_league = AsyncMock(side_effect=lambda lid: lg if lid == "GOOD" else None)
    client.get_league_rosters = AsyncMock(side_effect=rosters_for)
    client.get_league_users = AsyncMock(return_value=[])
    client.get_winners_bracket = AsyncMock(return_value=[])
    tools = TransactionTools(client, fresh_cache())

    result = await tools.get_league_history("GOOD")
    assert "error" not in result
    assert result["seasons_covered"] == 1
    assert result["seasons"][0]["league_id"] == "GOOD"
    assert result["chain_stopped_at"] == "DEAD"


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
    # Bracket mocked: the catch-all around it is gone (transient errors must
    # surface), so this test needs an explicit empty-bracket stub.
    client.get_winners_bracket = AsyncMock(return_value=[])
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
    # Fix 1: available-players now filters the client's cached full player
    # map (get_players) in memory; a dedicated active-map download must
    # NOT happen (get_active_players was removed as dead code — see the
    # real-class assertion at the end of this test).
    client.get_players = AsyncMock(return_value=active)
    client.get_league_rosters = AsyncMock(return_value=rosters)
    client.get_trending_players = AsyncMock(return_value=trending)
    tools = PlayerTools(client, fresh_cache())

    result = await tools.get_available_players(LEAGUE_ID, position="QB", limit=25)
    ids = [p["player_id"] for p in result["players"]]
    assert rostered_qb not in ids
    assert "19" not in ids
    # Reviewer nit: the fixture set now includes one live-recorded INACTIVE
    # QB (1907, Johnny Manziel, active=false) alongside the active QBs —
    # the in-memory active filter must exclude it from every result.
    assert "1907" in active and active["1907"].active is False
    assert "1907" not in ids
    # every returned player is an ACTIVE QB from the fixture set
    assert all(active[pid].active and active[pid].position == "QB" for pid in ids)
    # trending-add ranking: any player with trend adds sorts above 0-add players
    counts = [p["trend_adds_24h"] for p in result["players"]]
    assert counts == sorted(counts, reverse=True)
    # total excludes the inactive row AND the rostered actives
    active_qb_ids = {pid for pid, p in active.items() if p.active}
    assert result["total_available"] == len(active_qb_ids) - len(
        active_qb_ids & {rostered_qb, "19"}
    )
    # limit respected
    limited = await tools.get_available_players(LEAGUE_ID, position="QB", limit=2)
    assert limited["count"] == 2

    # bad limit rejected
    bad = await tools.get_available_players(LEAGUE_ID, limit=0)
    assert "error" in bad

    # get_active_players was removed from the real client as dead code
    # (available-players filters get_players in memory instead).
    from sleeper_mcp_server.sleeper_client import SleeperClient

    assert not hasattr(SleeperClient, "get_active_players")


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
