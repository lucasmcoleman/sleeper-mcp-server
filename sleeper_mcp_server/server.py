"""FastMCP server for the Sleeper Fantasy Football API."""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Literal, Optional

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import ToolAnnotations

from .sleeper_client import SleeperClient
from .cache import CacheManager
from .nfl_state import resolve_default_season
from .tools.league_tools import LeagueTools
from .tools.matchup_tools import MatchupTools
from .tools.player_tools import PlayerTools
from .tools.transaction_tools import TransactionTools
from .models import NflState

logger = logging.getLogger(__name__)

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)


@dataclass
class AppContext:
    client: SleeperClient
    cache: CacheManager
    league: LeagueTools
    player: PlayerTools
    matchup: MatchupTools
    transaction: TransactionTools


@asynccontextmanager
async def lifespan(_server: FastMCP) -> AsyncIterator[AppContext]:
    client = SleeperClient()
    cache = CacheManager()
    try:
        yield AppContext(
            client=client,
            cache=cache,
            league=LeagueTools(client, cache),
            player=PlayerTools(client, cache),
            matchup=MatchupTools(client, cache),
            transaction=TransactionTools(client, cache),
        )
    finally:
        await client.close()


mcp = FastMCP("sleeper-mcp-server", lifespan=lifespan)


def _ctx(ctx: Context) -> AppContext:
    return ctx.request_context.lifespan_context


async def _default_season(app: AppContext) -> str:
    return resolve_default_season(await app.client.get_nfl_state())


@mcp.tool(title="NFL State", annotations=READ_ONLY)
async def get_nfl_state(ctx: Context) -> NflState:
    """Get the current NFL season, week, and season type from Sleeper."""
    return await _ctx(ctx).client.get_nfl_state()


@mcp.tool(title="User Leagues", annotations=READ_ONLY)
async def get_user_leagues(username: str, ctx: Context, season: Optional[str] = None) -> dict[str, Any]:
    """Get all NFL leagues for a Sleeper username. Defaults to the current season."""
    app = _ctx(ctx)
    season = season or await _default_season(app)
    return await app.league.get_user_leagues(username=username, season=season)


@mcp.tool(title="League Info", annotations=READ_ONLY)
async def get_league_info(league_id: str, ctx: Context) -> dict[str, Any]:
    """Get detailed information about a specific league."""
    return await _ctx(ctx).league.get_league_info(league_id=league_id)


@mcp.tool(title="League Rosters", annotations=READ_ONLY)
async def get_league_rosters(league_id: str, ctx: Context) -> dict[str, Any]:
    """Get all team rosters in a league."""
    return await _ctx(ctx).league.get_league_rosters(league_id=league_id)


@mcp.tool(title="League Rosters with Draft Info", annotations=READ_ONLY)
async def get_league_rosters_with_draft_info(league_id: str, ctx: Context) -> dict[str, Any]:
    """Get all rosters with draft-position metadata per player."""
    return await _ctx(ctx).league.get_league_rosters_with_draft_info(league_id=league_id)


@mcp.tool(title="League Users", annotations=READ_ONLY)
async def get_league_users(league_id: str, ctx: Context) -> dict[str, Any]:
    """Get all users/participants in a league."""
    return await _ctx(ctx).league.get_league_users(league_id=league_id)


@mcp.tool(title="Roster-User Mapping", annotations=READ_ONLY)
async def get_roster_user_mapping(league_id: str, ctx: Context) -> dict[str, Any]:
    """Get a mapping of roster IDs to user names for a league."""
    return await _ctx(ctx).league.get_roster_user_mapping(league_id=league_id)


@mcp.tool(title="League Draft", annotations=READ_ONLY)
async def get_league_draft(league_id: str, ctx: Context) -> dict[str, Any]:
    """Get draft results and pick information for a league."""
    return await _ctx(ctx).league.get_league_draft(league_id=league_id)


@mcp.tool(title="Search Players", annotations=READ_ONLY)
async def search_players(
    query: str, ctx: Context,
    position: Optional[Literal["QB", "RB", "WR", "TE", "K", "DEF"]] = None,
) -> dict[str, Any]:
    """Search for players by name, with optional position filter."""
    return await _ctx(ctx).player.search_players(query=query, position=position)


@mcp.tool(title="Trending Players", annotations=READ_ONLY)
async def get_trending_players(
    ctx: Context,
    add_drop: Literal["add", "drop"] = "add",
    sport: str = "nfl",
) -> dict[str, Any]:
    """Get trending players (most added or dropped)."""
    return await _ctx(ctx).player.get_trending_players(sport=sport, add_drop=add_drop)


@mcp.tool(title="Player Stats", annotations=READ_ONLY)
async def get_player_stats(
    player_id: str, ctx: Context,
    season: Optional[str] = None, week: Optional[int] = None,
) -> dict[str, Any]:
    """Get a player's stats for a season (optionally one week)."""
    app = _ctx(ctx)
    season = season or await _default_season(app)
    return await app.player.get_player_stats(player_id=player_id, season=season, week=week)


@mcp.tool(title="Matchups", annotations=READ_ONLY)
async def get_matchups(league_id: str, week: int, ctx: Context) -> dict[str, Any]:
    """Get matchups for a specific week in a league."""
    return await _ctx(ctx).matchup.get_matchups(league_id=league_id, week=week)


@mcp.tool(title="Matchup Scores", annotations=READ_ONLY)
async def get_matchup_scores(league_id: str, week: int, ctx: Context) -> dict[str, Any]:
    """Get real-time scoring for matchups in a specific week."""
    return await _ctx(ctx).matchup.get_matchup_scores(league_id=league_id, week=week)


@mcp.tool(title="Transactions", annotations=READ_ONLY)
async def get_transactions(
    league_id: str, week: int, ctx: Context,
    type: Optional[Literal["trade", "waiver", "free_agent", "bomb"]] = None,
    roster_id: Optional[int] = None,
) -> dict[str, Any]:
    """Get a week's transactions: trades, waiver adds/drops, and FAAB bids.

    Optionally filter by transaction type or by a roster (team) involved.
    """
    return await _ctx(ctx).transaction.get_transactions(
        league_id=league_id, week=week, type=type, roster_id=roster_id
    )


@mcp.tool(title="Traded Picks", annotations=READ_ONLY)
async def get_traded_picks(league_id: str, ctx: Context) -> dict[str, Any]:
    """Get draft picks in a league that have changed owners, per season/round."""
    return await _ctx(ctx).transaction.get_traded_picks(league_id=league_id)


@mcp.tool(title="League Drafts", annotations=READ_ONLY)
async def get_league_drafts(league_id: str, ctx: Context) -> dict[str, Any]:
    """List all drafts for a league, including rookie drafts."""
    return await _ctx(ctx).transaction.get_league_drafts(league_id=league_id)


@mcp.tool(title="Draft Traded Picks", annotations=READ_ONLY)
async def get_draft_traded_picks(draft_id: str, ctx: Context) -> dict[str, Any]:
    """Get traded picks for a specific draft."""
    return await _ctx(ctx).transaction.get_draft_traded_picks(draft_id=draft_id)


@mcp.tool(title="Playoff Bracket", annotations=READ_ONLY)
async def get_playoff_bracket(
    league_id: str, ctx: Context,
    bracket: Literal["winners", "losers"] = "winners",
) -> dict[str, Any]:
    """Get the winners or losers playoff bracket with team names and advancement."""
    return await _ctx(ctx).transaction.get_playoff_bracket(
        league_id=league_id, bracket=bracket
    )


@mcp.tool(title="Player Projections", annotations=READ_ONLY)
async def get_projections(
    ctx: Context,
    week: Optional[int] = None,
    season: Optional[str] = None,
    season_type: str = "regular",
    limit: int = 50,
) -> dict[str, Any]:
    """Get player projections (week- or season-scoped) including ADP.

    WARNING: Sleeper's /projections endpoint is UNDOCUMENTED and may
    change or disappear without notice.
    """
    return await _ctx(ctx).player.get_projections(
        week=week, season=season, season_type=season_type, limit=limit
    )


@mcp.tool(title="User Drafts", annotations=READ_ONLY)
async def get_user_drafts(
    username: str, ctx: Context, season: Optional[str] = None
) -> dict[str, Any]:
    """Get all drafts a user took part in for a season (defaults to current)."""
    return await _ctx(ctx).transaction.get_user_drafts(username=username, season=season)


@mcp.tool(title="League History", annotations=READ_ONLY)
async def get_league_history(league_id: str, ctx: Context) -> dict[str, Any]:
    """Follow a league's previous_league_id chain (max 10 seasons) with standings."""
    return await _ctx(ctx).transaction.get_league_history(league_id=league_id)


@mcp.tool(title="Available Players", annotations=READ_ONLY)
async def get_available_players(
    league_id: str, ctx: Context,
    position: Optional[Literal["QB", "RB", "WR", "TE", "K", "DEF"]] = None,
    limit: int = 25,
) -> dict[str, Any]:
    """Active players not rostered in the league, ranked by trending adds."""
    return await _ctx(ctx).player.get_available_players(
        league_id=league_id, position=position, limit=limit
    )
