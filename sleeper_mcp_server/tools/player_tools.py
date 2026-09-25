"""
Player information and search tools for the Sleeper MCP server.

This module provides MCP tools for querying player information, statistics,
and trending data from the Sleeper Fantasy Football API.
"""

import asyncio
import logging
from typing import Any, Dict, Optional

from ..sleeper_client import SleeperClient, SleeperAPIError
from ..models import Player
from ..cache import (
    CacheManager,
    PLAYER_TTL,
    TRENDING_TTL,
)
from ..nfl_state import resolve_default_season

logger = logging.getLogger(__name__)

# Sleeper does not document the /projections endpoint on api.sleeper.com;
# it can change without notice, so cache it briefly.
PROJECTION_TTL = 1200  # 20 minutes

# Available-player rankings combine the league roster set with trending
# adds; both move daily, so a short cache keeps it fresh without hammering.
AVAILABLE_PLAYERS_TTL = 900  # ~15 minutes


class PlayerTools:
    """Collection of MCP tools for player information functionality."""
    
    def __init__(self, client: SleeperClient, cache: CacheManager):
        """
        Initialize player tools.
        
        Args:
            client: Sleeper API client instance
            cache: Cache manager instance
        """
        self.client = client
        self.cache = cache
    
    async def search_players(self, query: str, position: Optional[str] = None) -> dict:
        """
        Search for players by name with optional position filtering.
        
        Args:
            query: Player name or partial name to search for
            position: Optional position filter (QB, RB, WR, TE, K, DEF)
            
        Returns:
            Dictionary with player search results or error information
        """
        try:
            # Check cache first
            cache_key = f"search_players:{query}:{position or 'all'}"
            cached_result = self.cache.get(cache_key)
            if cached_result is not None:
                return cached_result
            
            # Get all players (this would normally be cached for a long time)
            all_players = await self.client.get_players("nfl")
            
            # Filter players by query
            matching_players = []
            query_lower = query.lower()
            
            for player_id, player in all_players.items():
                # Check if name matches
                if query_lower in player.full_name.lower():
                    # Apply position filter if specified
                    if position is None or player.position == position:
                        matching_players.append({
                            "player_id": player.player_id,
                            "full_name": player.full_name,
                            "position": player.position,
                            "team": player.team,
                            "status": player.status.value if player.status else None
                        })
            
            # Sort by relevance (exact matches first, then alphabetical)
            matching_players.sort(key=lambda p: (
                not p["full_name"].lower().startswith(query_lower),
                p["full_name"]
            ))
            
            # Limit results to prevent overwhelming response
            matching_players = matching_players[:20]
            
            result = {
                "query": query,
                "position_filter": position,
                "total_results": len(matching_players),
                "players": matching_players
            }
            
            # Cache for 1 hour
            self.cache.set(cache_key, result, PLAYER_TTL)
            
            logger.info(f"Found {len(matching_players)} players matching '{query}'")
            return result
            
        except SleeperAPIError as e:
            logger.error(f"API error searching players: {e}")
            return {
                "error": f"Failed to search players: {e}",
                "retry_after": getattr(e, 'retry_after', None)
            }
        except Exception as e:
            logger.error(f"Unexpected error searching players: {e}")
            return {
                "error": "An unexpected error occurred while searching players",
                "suggestions": ["Try again in a few moments"]
            }
    
    async def get_trending_players(self, sport: str = "nfl", add_drop: str = "add") -> dict:
        """
        Get trending players (most added/dropped).
        
        Args:
            sport: Sport type (default: "nfl")
            add_drop: Type of trend - "add" or "drop" (default: "add")
            
        Returns:
            Dictionary with trending players or error information
        """
        try:
            # Validate add_drop parameter
            if add_drop not in ["add", "drop"]:
                return {
                    "error": "Invalid add_drop parameter. Must be 'add' or 'drop'",
                    "suggestions": ["Use 'add' for most added players", "Use 'drop' for most dropped players"]
                }
            
            # Check cache first
            cache_key = f"trending_players:{sport}:{add_drop}"
            cached_result = self.cache.get(cache_key)
            if cached_result is not None:
                return cached_result
            
            # Get trending players from API
            trending_data = await self.client.get_trending_players(sport, add_drop)
            
            if not trending_data:
                return {
                    "error": f"No trending {add_drop} data available for {sport}",
                    "suggestions": ["Try again later", "Check if the sport parameter is correct"]
                }
            
            # Get player details for trending players
            all_players = await self.client.get_players(sport)
            
            trending_players = []
            for trend in trending_data[:15]:  # Limit to top 15
                player_id = trend.player_id
                if player_id in all_players:
                    player = all_players[player_id]
                    trending_players.append({
                        "player_id": player.player_id,
                        "full_name": player.full_name,
                        "position": player.position,
                        "team": player.team,
                        "count": trend.count,
                        "status": player.status.value if player.status else None
                    })
            
            result = {
                "sport": sport,
                "trend_type": add_drop,
                "total_results": len(trending_players),
                "players": trending_players
            }
            
            # Cache for 30 minutes (trending data changes frequently)
            self.cache.set(cache_key, result, TRENDING_TTL)
            
            logger.info(f"Retrieved {len(trending_players)} trending {add_drop} players")
            return result
            
        except SleeperAPIError as e:
            logger.error(f"API error getting trending players: {e}")
            return {
                "error": f"Failed to retrieve trending players: {e}",
                "retry_after": getattr(e, 'retry_after', None)
            }
        except Exception as e:
            logger.error(f"Unexpected error getting trending players: {e}")
            return {
                "error": "An unexpected error occurred while retrieving trending players",
                "suggestions": ["Try again in a few moments"]
            }
    
    async def get_player_stats(
        self, player_id: str, season: str, week: Optional[int] = None
    ) -> dict[str, Any]:
        """Get a single player's statistics for a season (optionally one week)."""
        try:
            cache_key = f"player_stats:{player_id}:{season}:{week or 'season'}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            raw = await self.client.get_player_stats(player_id, season, week=week)
            stats = raw.get("stats", raw) if isinstance(raw, dict) else {}

            all_players = await self.client.get_players("nfl")
            info = all_players.get(player_id)

            result = {
                "player_id": player_id,
                "season": season,
                "week": week,
                "player_name": info.full_name if info else "Unknown",
                "position": info.position if info else "Unknown",
                "team": info.team if info else "Unknown",
                "stats": stats,
            }
            self.cache.set(cache_key, result, PLAYER_TTL)
            return result
        except SleeperAPIError as e:
            logger.error(f"API error getting player stats: {e}")
            return {"error": f"Failed to retrieve player stats: {e}",
                    "retry_after": getattr(e, "retry_after", None)}

    async def get_projections(
        self,
        week: Optional[int] = None,
        season: Optional[str] = None,
        season_type: str = "regular",
        limit: int = 50,
    ) -> dict:
        """Player projections for a week or a full season.

        NOTE: The /projections endpoint is UNDOCUMENTED by Sleeper and may
        change or disappear without notice.
        """
        try:
            if week is None and season is None:
                return {
                    "error": "Provide week, season, or both",
                    "suggestions": [
                        "week=N for week-scoped projections",
                        "season=YYYY for full-season projections"
                    ],
                }
            if season is None:
                state = await self.client.get_nfl_state()
                season = resolve_default_season(state)

            cache_key = f"projections:{season}:{week or 'season'}:{season_type}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            positions = ["QB", "RB", "WR", "TE", "K", "DEF"]
            if week is not None:
                rows = await self.client.get_projections(
                    season, week=week, season_type=season_type
                )
                scope = f"week {week}"
            else:
                rows = await self.client.get_season_projections(
                    season, positions, season_type=season_type
                )
                scope = "season"

            all_players = await self.client.get_players("nfl")

            projections = []
            for row in rows:
                player_id = row.get("player_id")
                info = all_players.get(player_id)
                stats = row.get("stats") or {}
                projections.append(
                    {
                        "player_id": player_id,
                        "player_name": info.full_name if info else f"Player {player_id}",
                        "position": info.position if info else row.get("category"),
                        "team": info.team if info else None,
                        "pts_ppr": stats.get("pts_ppr"),
                        "pts_half_ppr": stats.get("pts_half_ppr"),
                        "pts_std": stats.get("pts_std"),
                        "adp": stats.get("adp_dd_ppr")
                        or stats.get("adp_std")
                        or stats.get("pos_adp_dd_ppr"),
                    }
                )
            projections.sort(
                key=lambda p: (
                    -float(p["pts_ppr"] or 0),
                    p["player_name"],
                )
            )
            # Truncate AFTER sorting so the result is the top N by points,
            # not the first N rows in whatever order the API returned.
            projections = projections[:limit]

            result = {
                "season": season,
                "week": week,
                "scope": scope,
                "season_type": season_type,
                "count": len(projections),
                "projections": projections,
                "warning": (
                    "Sleeper's /projections endpoint is undocumented and "
                    "may change without notice."
                ),
            }
            self.cache.set(cache_key, result, PROJECTION_TTL)
            logger.info(f"Retrieved {len(projections)} projections ({scope}, {season})")
            return result

        except SleeperAPIError as e:
            logger.error(f"API error getting projections: {e}")
            return {"error": f"Failed to retrieve projections: {e}",
                    "retry_after": getattr(e, "retry_after", None)}
        except Exception as e:
            logger.error(f"Unexpected error getting projections: {e}")
            return {
                "error": "An unexpected error occurred while retrieving projections",
                "suggestions": ["Try again in a few moments"],
            }

    async def get_available_players(
        self,
        league_id: str,
        position: Optional[str] = None,
        limit: int = 25,
    ) -> dict:
        """Active players undrafted/rosterless in a league, ranked by trending adds.

        Uses the client's 24h-cached full player catalog (``get_players``) and
        filters it in memory for active/position, instead of re-downloading the
        active-player map on every call.
        """
        try:
            if limit < 1 or limit > 100:
                return {
                    "error": "limit must be between 1 and 100",
                    "suggestions": ["Use limit=25 for a typical query"]
                }
            cache_key = f"available_players:{league_id}:{position or 'all'}:{limit}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            players, rosters, trending = await asyncio.gather(
                self.client.get_players("nfl"),
                self.client.get_league_rosters(league_id),
                self.client.get_trending_players("nfl", "add", limit=100),
                return_exceptions=True,
            )
            if isinstance(players, Exception) or not players:
                return {
                    "error": "No active players could be retrieved",
                    "suggestions": ["Try again in a few moments"],
                }
            if isinstance(rosters, Exception):
                rosters = []
            if isinstance(trending, Exception):
                trending = []

            # In-memory filter over the cached catalog: active players only,
            # optionally narrowed to one position.
            pos_upper = position.upper() if position else None
            active: Dict[str, Player] = {
                pid: p
                for pid, p in players.items()
                if p.active
                and (pos_upper is None or p.position == pos_upper)
            }

            rostered: set = set()
            for roster in rosters:
                rostered.update(roster.players or [])
                rostered.update(roster.reserve or [])
                rostered.update(roster.taxi or [])

            trend_count = {t.player_id: t.count for t in trending}
            available = [pid for pid in active if pid not in rostered]

            def sort_key(pid: str) -> tuple:
                player = active[pid]
                return (
                    -trend_count.get(pid, 0),
                    -(float((player.stats or {}).get("pts_ppr", 0) or 0)),
                    player.full_name or pid,
                )

            available.sort(key=sort_key)
            top = available[:limit]

            players_out = [
                {
                    "player_id": pid,
                    "full_name": active[pid].full_name,
                    "position": active[pid].position,
                    "team": active[pid].team,
                    "trend_adds_24h": trend_count.get(pid, 0),
                }
                for pid in top
            ]
            result = {
                "league_id": league_id,
                "position_filter": position,
                "total_available": len(available),
                "count": len(players_out),
                "players": players_out,
            }
            self.cache.set(cache_key, result, AVAILABLE_PLAYERS_TTL)
            logger.info(
                f"Retrieved {len(players_out)} available players for league {league_id}"
            )
            return result

        except SleeperAPIError as e:
            logger.error(f"API error getting available players: {e}")
            return {"error": f"Failed to retrieve available players: {e}",
                    "retry_after": getattr(e, "retry_after", None)}
        except Exception as e:
            logger.error(f"Unexpected error getting available players: {e}")
            return {
                "error": "An unexpected error occurred while retrieving available players",
                "suggestions": ["Try again in a few moments"],
            }
