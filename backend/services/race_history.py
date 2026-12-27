"""Race results bundled with the project, and the pre-race features built from them.

Every feature uses only what is known before the race starts: the grid, qualifying,
and results from earlier races.
"""
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "race_results.csv"
RECENT_RACES = 3

FEATURE_NAMES = [
    "grid_position",
    "qualifying_gap_pct",
    "driver_points_share",
    "team_points_share",
    "recent_finish",
]


@lru_cache(maxsize=1)
def load_results() -> pd.DataFrame:
    results = pd.read_csv(DATA_PATH)
    return results.sort_values(["season", "round", "finish_position"]).reset_index(drop=True)


def add_features(results: pd.DataFrame) -> pd.DataFrame:
    """Add the model features to a table of results ordered by season and round."""
    df = results.copy()
    race = ["season", "round"]

    # A grid of 0 means a pit lane start, behind everyone else
    field_size = df.groupby(race)["driver"].transform("size")
    df["grid_position"] = df["grid"].where(df["grid"] > 0, field_size)

    pole_time = df.groupby(race)["qualifying_time"].transform("min")
    df["qualifying_gap_pct"] = (df["qualifying_time"] / pole_time - 1) * 100

    # Points before this race, as a share of the leader's. Blank for the first race of a season.
    for who, name in (("driver", "driver_points_share"), ("team", "team_points_share")):
        per_race = df.groupby(["season", who, "round"], as_index=False)["points"].sum()
        per_race["before"] = per_race.groupby(["season", who])["points"].cumsum() - per_race["points"]
        before = df[["season", who, "round"]].merge(per_race, on=["season", who, "round"], how="left")["before"]
        before.index = df.index
        leader = before.groupby([df["season"], df["round"]]).transform("max")
        df[name] = (before / leader).where(leader > 0)

    df["recent_finish"] = df.groupby("driver")["finish_position"].transform(
        lambda finishes: finishes.shift().rolling(RECENT_RACES, min_periods=1).mean()
    )
    return df


@lru_cache(maxsize=1)
def load_features() -> pd.DataFrame:
    return add_features(load_results())


def race_features(season: int, round_num: int) -> pd.DataFrame:
    """Features for one bundled race in the shape the API uses, or an empty table."""
    df = load_features()
    df = df[(df["season"] == season) & (df["round"] == round_num)]
    if df.empty:
        return pd.DataFrame()
    columns = ["driver", "team", "qualifying_position", "qualifying_time", *FEATURE_NAMES]
    out = df[columns + ["finish_position", "points", "status"]].rename(
        columns={"finish_position": "final_position", "points": "points_scored", "status": "race_status"}
    )
    return out.sort_values("grid_position").reset_index(drop=True)


def season_races(season: int) -> List[Dict]:
    df = load_results()
    races = df[df["season"] == season].drop_duplicates("round")
    return [{"round": int(r.round), "name": r.race, "date": r.date} for r in races.itertuples()]
