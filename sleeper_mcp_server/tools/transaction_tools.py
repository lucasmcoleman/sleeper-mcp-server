"""
Transaction, traded-pick, draft, bracket, and history tools for the Sleeper
MCP server.

Read-only views over the public Sleeper REST endpoints for week-by-week
transactions, traded draft picks, drafts, playoff brackets, and the
previous-league history chain.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional

from ..cache import (
    CacheManager,
    LEAGUE_SETTINGS_TTL,
    MATCHUP_FINAL_TTL,
    MATCHUP_LIVE_TTL,
)
from ..models import BracketEntry, Player
from ..nfl_state import resolve_default_season
from ..sleeper_client import SleeperAPIError, SleeperClient
from .league_tools import build_team_display_map

logger = logging.getLogger(__name__)

# Playoff brackets: finished brackets are static and an active bracket only
# updates once a week at most — 1h is plenty either way.
BRACKET_TTL = 3600

TRADED_PICKS_TTL = 3600  # pick ownership moves with trades, not minute to minute

VALID_TRANSACTION_TYPES = ("trade", "waiver", "free_agent", "bomb")


class TransactionTools:
    """MCP tools for transactions, traded picks, drafts, brackets, and history."""

    def __init__(self, client: SleeperClient, cache: CacheManager):
        self.client = client
        self.cache = cache

    async def _team_display_map(self, league_id: str) -> Dict[Any, str]:
        """roster_id -> team display name for a league (best effort)."""
        try:
            rosters, users = await asyncio.gather(
                self.client.get_league_rosters(league_id),
                self.client.get_league_users(league_id),
                return_exceptions=True,
            )
            if isinstance(rosters, Exception):
                rosters = []
            if isinstance(users, Exception):
                users = []
            return build_team_display_map(rosters, users)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"Could not build team display map for {league_id}: {e}")
            return {}

    def _player_name(self, player_map: Dict[str, Player], player_id: str) -> str:
        player = player_map.get(player_id)
        return player.full_name if player else f"Player {player_id}"

    # ------------------------------------------------------------------
    # 1. get_transactions
    # ------------------------------------------------------------------
    async def get_transactions(
        self,
        league_id: str,
        week: int,
        type: Optional[str] = None,
        roster_id: Optional[int] = None,
    ) -> dict:
        """Transactions for a week: trades, waiver adds/drops, FAAB bids."""
        try:
            if type is not None and type not in VALID_TRANSACTION_TYPES:
                return {
                    "error": f"Invalid type '{type}'",
                    "suggestions": [
                        f"Use one of: {', '.join(VALID_TRANSACTION_TYPES)}"
                    ],
                }

            cache_key = f"transactions:{league_id}:{week}:{type or 'all'}:{roster_id or 'all'}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            txns, team_map, all_players = await asyncio.gather(
                self.client.get_league_transactions(league_id, week),
                self._team_display_map(league_id),
                self.client.get_players("nfl"),
                return_exceptions=True,
            )
            # A failed transactions fetch (429/500/etc.) must surface as an
            # error, not silently become '0 transactions' cached for the TTL.
            if isinstance(txns, Exception):
                raise txns
            if isinstance(all_players, Exception) or not all_players:
                all_players = {}

            transactions: List[dict] = []
            for txn in txns:
                txn_type = txn.get("type")
                if type is not None and txn_type != type:
                    continue
                roster_ids = txn.get("roster_ids") or []
                if roster_id is not None and roster_id not in roster_ids:
                    continue

                entry: Dict[str, Any] = {
                    "transaction_id": txn.get("transaction_id"),
                    "type": txn_type,
                    "status": txn.get("status"),
                    "week": txn.get("leg"),
                    "created": txn.get("created"),
                    "roster_ids": roster_ids,
                    "teams": [
                        team_map.get(rid, f"Team {rid}") for rid in roster_ids
                    ],
                }

                settings = txn.get("settings") or {}
                waiver_bid = settings.get("waiver_bid")
                if waiver_bid is not None:
                    entry["faab_bid"] = waiver_bid

                adds = txn.get("adds") or {}
                drops = txn.get("drops") or {}
                entry["adds"] = [
                    {
                        "player_id": pid,
                        "player_name": self._player_name(all_players, pid),
                        "roster_id": rid,
                        "team": team_map.get(rid, f"Team {rid}"),
                    }
                    for pid, rid in adds.items()
                ]
                entry["drops"] = [
                    {
                        "player_id": pid,
                        "player_name": self._player_name(all_players, pid),
                        "roster_id": rid,
                        "team": team_map.get(rid, f"Team {rid}"),
                    }
                    for pid, rid in drops.items()
                ]

                # Traded draft picks: real transaction payloads carry a
                # 'draft_picks' array (docs: roster_id = ORIGINAL owner,
                # previous_owner_id = previous holder, owner_id = new holder).
                # The old code read a 'trades' key that no payload has.
                draft_picks = txn.get("draft_picks") or []
                if draft_picks:
                    entry["traded_draft_picks"] = [
                        {
                            "season": p.get("season"),
                            "round": p.get("round"),
                            "original_owner_roster_id": p.get("roster_id"),
                            "original_owner_team": team_map.get(
                                p.get("roster_id"),
                                f"Team {p.get('roster_id')}",
                            ),
                            "previous_owner_roster_id": p.get("previous_owner_id"),
                            "previous_owner_team": team_map.get(
                                p.get("previous_owner_id"),
                                f"Team {p.get('previous_owner_id')}",
                            )
                            if p.get("previous_owner_id") is not None
                            else None,
                            "new_owner_roster_id": p.get("owner_id"),
                            "new_owner_team": team_map.get(
                                p.get("owner_id"),
                                f"Team {p.get('owner_id')}",
                            )
                            if p.get("owner_id") is not None
                            else None,
                        }
                        for p in draft_picks
                    ]

                # FAAB budget transfers: {sender, receiver, amount} in
                # roster ids; resolve both sides to team names.
                wb_transfers = txn.get("waiver_budget") or []
                if wb_transfers:
                    entry["waiver_budget_changes"] = [
                        {
                            "sender_roster_id": t.get("sender"),
                            "sender_team": team_map.get(
                                t.get("sender"), f"Team {t.get('sender')}"
                            ),
                            "receiver_roster_id": t.get("receiver"),
                            "receiver_team": team_map.get(
                                t.get("receiver"), f"Team {t.get('receiver')}"
                            ),
                            "amount": t.get("amount"),
                        }
                        for t in wb_transfers
                    ]

                transactions.append(entry)

            result = {
                "league_id": league_id,
                "week": week,
                "filters": {"type": type, "roster_id": roster_id},
                "count": len(transactions),
                "transactions": transactions,
            }

            # Same week-vs-NFL-state idea as matchup tools: a current or
            # future week is still live (short TTL); a past week is final.
            try:
                state = await self.client.get_nfl_state()
                in_live_window = (
                    state.season_type in ("regular", "post") and week >= state.week
                )
                ttl = MATCHUP_LIVE_TTL if in_live_window else MATCHUP_FINAL_TTL
            except Exception:
                ttl = MATCHUP_LIVE_TTL

            self.cache.set(cache_key, result, ttl)
            logger.info(
                f"Retrieved {len(transactions)} transactions for league "
                f"{league_id}, week {week}"
            )
            return result

        except SleeperAPIError as e:
            logger.error(f"API error getting transactions: {e}")
            return {
                "error": f"Failed to retrieve transactions: {e}",
                "retry_after": getattr(e, "retry_after", None),
            }
        except Exception as e:
            logger.error(f"Unexpected error getting transactions: {e}")
            return {
                "error": "An unexpected error occurred while retrieving transactions",
                "suggestions": ["Try again in a few moments"],
            }

    # ------------------------------------------------------------------
    # 2. get_traded_picks (league-level)
    # ------------------------------------------------------------------
    async def get_traded_picks(self, league_id: str) -> dict:
        """Draft picks that have changed hands, per season and round."""
        try:
            cache_key = f"traded_picks:{league_id}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            picks, team_map = await asyncio.gather(
                self.client.get_traded_picks(league_id),
                self._team_display_map(league_id),
            )

            formatted = []
            for pick in picks:
                # Per Sleeper docs: roster_id = the pick's ORIGINAL owner,
                # owner_id = current holder, previous_owner_id = last hop
                # only. The old code reported previous_owner_id as the
                # original owner, so a 2->3->5 pick reported 3 as original.
                orig_roster_id = pick.get("roster_id")
                owner_id = pick.get("owner_id")
                prev_owner_id = pick.get("previous_owner_id")
                formatted.append(
                    {
                        "season": pick.get("season"),
                        "round": pick.get("round"),
                        "roster_id": orig_roster_id,
                        "current_owner": owner_id,
                        "current_owner_team": (
                            team_map.get(owner_id, f"Team {owner_id}")
                            if owner_id is not None
                            else None
                        ),
                        "original_owner": orig_roster_id,
                        "original_owner_team": (
                            team_map.get(orig_roster_id, f"Team {orig_roster_id}")
                            if orig_roster_id is not None
                            else None
                        ),
                        "previous_owner": prev_owner_id,
                        "previous_owner_team": (
                            team_map.get(prev_owner_id, f"Team {prev_owner_id}")
                            if prev_owner_id is not None
                            else None
                        ),
                        # 'traded_via' metadata (transaction linkage) is not
                        # always present in the API payload; report it when it is.
                        "traded_via": pick.get("traded_via"),
                        "part_of_trade": bool(pick.get("traded_via")),
                    }
                )

            formatted.sort(key=lambda p: (str(p["season"]), p["round"] or 0))
            result = {
                "league_id": league_id,
                "count": len(formatted),
                "traded_picks": formatted,
            }
            self.cache.set(cache_key, result, TRADED_PICKS_TTL)
            logger.info(f"Retrieved {len(formatted)} traded picks for {league_id}")
            return result

        except SleeperAPIError as e:
            logger.error(f"API error getting traded picks: {e}")
            return {
                "error": f"Failed to retrieve traded picks: {e}",
                "retry_after": getattr(e, "retry_after", None),
            }
        except Exception as e:
            logger.error(f"Unexpected error getting traded picks: {e}")
            return {
                "error": "An unexpected error occurred while retrieving traded picks",
                "suggestions": ["Try again in a few moments"],
            }

    # ------------------------------------------------------------------
    # 3. get_league_drafts / get_draft_traded_picks
    # ------------------------------------------------------------------
    async def get_league_drafts(self, league_id: str) -> dict:
        """All drafts for a league, including rookie drafts."""
        try:
            cache_key = f"league_drafts:{league_id}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            drafts = await self.client.get_league_drafts(league_id)
            formatted = [
                {
                    "draft_id": d.get("draft_id"),
                    "season": d.get("season"),
                    "season_type": d.get("season_type"),
                    "type": d.get("type"),
                    "status": d.get("status"),
                    "start_time": d.get("start_time"),
                    "rounds": (d.get("settings") or {}).get("rounds"),
                    "teams": (d.get("settings") or {}).get("teams"),
                    "name": (d.get("metadata") or {}).get("name"),
                }
                for d in drafts
            ]
            formatted.sort(key=lambda d: str(d["season"]))
            result = {
                "league_id": league_id,
                "count": len(formatted),
                "drafts": formatted,
            }
            self.cache.set(cache_key, result, LEAGUE_SETTINGS_TTL)
            logger.info(f"Retrieved {len(formatted)} drafts for {league_id}")
            return result

        except SleeperAPIError as e:
            logger.error(f"API error getting league drafts: {e}")
            return {
                "error": f"Failed to retrieve league drafts: {e}",
                "retry_after": getattr(e, "retry_after", None),
            }
        except Exception as e:
            logger.error(f"Unexpected error getting league drafts: {e}")
            return {
                "error": "An unexpected error occurred while retrieving league drafts",
                "suggestions": ["Try again in a few moments"],
            }

    async def get_draft_traded_picks(self, draft_id: str) -> dict:
        """Traded picks for one specific draft."""
        try:
            cache_key = f"draft_traded_picks:{draft_id}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            picks = await self.client.get_draft_traded_picks(draft_id)
            result = {
                "draft_id": draft_id,
                "count": len(picks),
                "traded_picks": picks,
            }
            self.cache.set(cache_key, result, LEAGUE_SETTINGS_TTL)
            logger.info(f"Retrieved {len(picks)} draft traded picks for {draft_id}")
            return result

        except SleeperAPIError as e:
            logger.error(f"API error getting draft traded picks: {e}")
            return {
                "error": f"Failed to retrieve draft traded picks: {e}",
                "retry_after": getattr(e, "retry_after", None),
            }
        except Exception as e:
            logger.error(f"Unexpected error getting draft traded picks: {e}")
            return {
                "error": "An unexpected error occurred while retrieving draft traded picks",
                "suggestions": ["Try again in a few moments"],
            }

    # ------------------------------------------------------------------
    # 4. get_playoff_bracket
    # ------------------------------------------------------------------
    async def get_playoff_bracket(self, league_id: str, bracket: str = "winners") -> dict:
        """Winners or losers playoff bracket with team display names."""
        try:
            if bracket not in ("winners", "losers"):
                return {
                    "error": f"Invalid bracket '{bracket}'",
                    "suggestions": ["Use 'winners' or 'losers'"],
                }

            cache_key = f"playoff_bracket:{league_id}:{bracket}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            if bracket == "winners":
                entries = await self.client.get_winners_bracket(league_id)
            else:
                entries = await self.client.get_losers_bracket(league_id)
            team_map = await self._team_display_map(league_id)

            # Match lookup so t*_from can say "winner of match N".
            by_match: Dict[Any, BracketEntry] = {e.m: e for e in entries}

            formatted = []
            for entry in entries:
                item: Dict[str, Any] = {
                    "match": entry.m,
                    "round": entry.r,
                    "placement": entry.p,
                    "t1": entry.t1,
                    "t1_team": team_map.get(entry.t1, f"Team {entry.t1}") if entry.t1 else None,
                    "t2": entry.t2,
                    "t2_team": team_map.get(entry.t2, f"Team {entry.t2}") if entry.t2 else None,
                    "t1_score": entry.t1_score,
                    "t2_score": entry.t2_score,
                    "w": entry.w,
                    "w_team": team_map.get(entry.w, f"Team {entry.w}") if entry.w else None,
                    "l": entry.l,
                    "l_team": team_map.get(entry.l, f"Team {entry.l}") if entry.l else None,
                }
                for side in ("t1", "t2"):
                    src = getattr(entry, f"{side}_from")
                    if src is None:
                        item[f"{side}_from"] = None
                        continue
                    desc: Dict[str, Any] = dict(src)
                    if "w" in src:
                        src_match = by_match.get(src["w"])
                        src_winner = (
                            team_map.get(src_match.w, f"Team {src_match.w}")
                            if src_match and src_match.w
                            else None
                        )
                        desc["readable"] = (
                            f"winner of match {src['w']}"
                            + (f" ({src_winner})" if src_winner else "")
                        )
                    elif "l" in src:
                        src_match = by_match.get(src["l"])
                        src_loser = (
                            team_map.get(src_match.l, f"Team {src_match.l}")
                            if src_match and src_match.l
                            else None
                        )
                        desc["readable"] = (
                            f"loser of match {src['l']}"
                            + (f" ({src_loser})" if src_loser else "")
                        )
                    item[f"{side}_from"] = desc
                formatted.append(item)

            result = {
                "league_id": league_id,
                "bracket": bracket,
                "count": len(formatted),
                "entries": formatted,
            }
            self.cache.set(cache_key, result, BRACKET_TTL)
            logger.info(f"Retrieved {bracket} bracket with {len(formatted)} entries for {league_id}")
            return result

        except SleeperAPIError as e:
            logger.error(f"API error getting playoff bracket: {e}")
            return {
                "error": f"Failed to retrieve playoff bracket: {e}",
                "retry_after": getattr(e, "retry_after", None),
            }
        except Exception as e:
            logger.error(f"Unexpected error getting playoff bracket: {e}")
            return {
                "error": "An unexpected error occurred while retrieving the playoff bracket",
                "suggestions": ["Try again in a few moments"],
            }

    # ------------------------------------------------------------------
    # 6. get_user_drafts
    # ------------------------------------------------------------------
    async def get_user_drafts(
        self, username: str, season: Optional[str] = None
    ) -> dict:
        """All drafts a user participated in for a season."""
        try:
            user = await self.client.get_user(username)
            if user is None:
                return {
                    "error": f"User '{username}' not found",
                    "suggestions": [
                        "Check the username spelling",
                        "Ensure the user has a public Sleeper profile",
                    ],
                }
            if season is None:
                state = await self.client.get_nfl_state()
                season = resolve_default_season(state)

            cache_key = f"user_drafts:{username}:{season}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            drafts = await self.client.get_drafts_for_user(
                user.user_id, "nfl", season
            )
            formatted = [
                {
                    "draft_id": d.get("draft_id"),
                    "league_id": d.get("league_id"),
                    "season": d.get("season"),
                    "season_type": d.get("season_type"),
                    "type": d.get("type"),
                    "status": d.get("status"),
                    "start_time": d.get("start_time"),
                    "name": (d.get("metadata") or {}).get("name"),
                }
                for d in drafts
            ]
            result = {
                "username": username,
                "user_id": user.user_id,
                "season": season,
                "count": len(formatted),
                "drafts": formatted,
            }
            self.cache.set(cache_key, result, LEAGUE_SETTINGS_TTL)
            logger.info(f"Retrieved {len(formatted)} drafts for user {username} ({season})")
            return result

        except SleeperAPIError as e:
            logger.error(f"API error getting user drafts: {e}")
            return {
                "error": f"Failed to retrieve user drafts: {e}",
                "retry_after": getattr(e, "retry_after", None),
            }
        except Exception as e:
            logger.error(f"Unexpected error getting user drafts: {e}")
            return {
                "error": "An unexpected error occurred while retrieving user drafts",
                "suggestions": ["Try again in a few moments"],
            }

    # ------------------------------------------------------------------
    # 7. get_league_history
    # ------------------------------------------------------------------
    async def get_league_history(self, league_id: str) -> dict:
        """Follow the previous_league_id chain (max 10 hops), one entry per season."""
        try:
            cache_key = f"league_history:{league_id}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

            seasons: List[dict] = []
            seen: set = set()
            current_id: Optional[str] = league_id
            hops = 0
            stopped_at: Optional[str] = None
            while current_id and current_id not in seen and hops < 10:
                seen.add(current_id)
                # A 404 mid-chain (deleted league, broken previous_league_id)
                # stops the walk gracefully; return what was collected rather
                # than aborting the whole history.
                try:
                    league = await self.client.get_league(current_id)
                    rosters = await self.client.get_league_rosters(current_id)
                    users = await self.client.get_league_users(current_id)
                except SleeperAPIError as e:
                    logger.warning(
                        f"League history chain stopped at {current_id}: {e}"
                    )
                    stopped_at = current_id
                    break
                if league is None:
                    break
                team_map = build_team_display_map(rosters, users)

                standings = []
                for roster in rosters:
                    s = roster.settings or {}
                    standings.append(
                        {
                            "roster_id": roster.roster_id,
                            # team_map is keyed by roster_id (see
                            # build_team_display_map), not owner_id.
                            "team": team_map.get(
                                roster.roster_id, f"Team {roster.roster_id}"
                            ),
                            "wins": s.get("wins", 0),
                            "losses": s.get("losses", 0),
                            "ties": s.get("ties", 0),
                            "fpts": s.get("fpts", 0),
                        }
                    )
                standings.sort(
                    key=lambda x: (
                        -x["wins"],
                        x["losses"],
                        -float(x["fpts"] or 0),
                    )
                )

                # Champion = the playoff winner, not the best regular-season
                # record: the winners-bracket p=1 match's winner first, then
                # league.metadata.latest_league_winner_roster_id, and only
                # then the best-record team (explicitly labelled as such).
                # Only a missing bracket (404 / empty) may fall back: a
                # transient failure (429/5xx/network) must surface as an
                # error via the outer handler, never silently downgrade the
                # champion and cache that wrong answer for 24h.
                try:
                    bracket = await self.client.get_winners_bracket(current_id)
                except SleeperAPIError as e:
                    if e.status_code == 404:
                        logger.info(
                            f"No winners bracket recorded for {current_id}; "
                            "falling back to metadata/best-record champion"
                        )
                        bracket = []
                    else:
                        raise
                final_match = next(
                    (e for e in (bracket or []) if e.p == 1 and e.w), None
                )
                meta = league.metadata or {}
                meta_winner = meta.get("latest_league_winner_roster_id")
                if final_match is not None:
                    champ_roster_id = final_match.w
                    champion_source = "playoff_bracket"
                elif meta_winner is not None:
                    champ_roster_id = int(meta_winner)
                    champion_source = "league_metadata"
                elif standings:
                    champ_roster_id = standings[0]["roster_id"]
                    champion_source = "best_regular_season_record (no playoff data)"
                else:
                    champ_roster_id = None
                    champion_source = None
                champion = next(
                    (s for s in standings if s["roster_id"] == champ_roster_id),
                    (
                        {
                            "roster_id": champ_roster_id,
                            "team": team_map.get(
                                champ_roster_id, f"Team {champ_roster_id}"
                            ),
                        }
                        if champ_roster_id is not None
                        else None
                    ),
                )

                seasons.append(
                    {
                        "league_id": current_id,
                        "name": league.name,
                        "season": league.season,
                        "status": league.status.value,
                        "champion": champion,
                        "champion_source": champion_source,
                        "standings": standings,
                    }
                )
                current_id = league.previous_league_id
                hops += 1

            if not seasons:
                return {
                    "error": (
                        f"No league history could be retrieved from {league_id}"
                    ),
                    "stopped_at": stopped_at,
                }

            result = {
                "starting_league_id": league_id,
                "seasons_covered": len(seasons),
                "seasons": seasons,
            }
            if stopped_at:
                result["chain_stopped_at"] = stopped_at
            self.cache.set(cache_key, result, LEAGUE_SETTINGS_TTL)
            logger.info(f"Retrieved league history: {len(seasons)} seasons from {league_id}")
            return result

        except SleeperAPIError as e:
            logger.error(f"API error getting league history: {e}")
            return {
                "error": f"Failed to retrieve league history: {e}",
                "retry_after": getattr(e, "retry_after", None),
            }
        except Exception as e:
            logger.error(f"Unexpected error getting league history: {e}")
            return {
                "error": "An unexpected error occurred while retrieving league history",
                "suggestions": ["Try again in a few moments"],
            }
