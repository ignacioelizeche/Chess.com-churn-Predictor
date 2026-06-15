import requests
import time
import os
import pandas as pd
from datetime import datetime, timezone


BASE_URL = "https://api.chess.com/pub"
HEADERS = {
    "User-Agent": "churn-predictor/1.0 (username: ignacioeli; contact: ignacio@elizeche.com)"
}
SLEEP_BETWEEN_REQUESTS = 0.1


def fetch_json(url: str) -> dict | None:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code == 200:
            return resp.json()
        elif resp.status_code == 429:
            time.sleep(5)
            return fetch_json(url)
        else:
            return None
    except requests.RequestException:
        return None


def get_player_profile(username: str) -> dict | None:
    return fetch_json(f"{BASE_URL}/player/{username}")


def get_player_stats(username: str) -> dict | None:
    return fetch_json(f"{BASE_URL}/player/{username}/stats")


def get_player_archives(username: str) -> list:
    data = fetch_json(f"{BASE_URL}/player/{username}/games/archives")
    if data and "archives" in data:
        return data["archives"]
    return []


def parse_stats_for_time_control(stats: dict, key: str) -> dict:
    tc = stats.get(key, {})
    last = tc.get("last", {})
    best = tc.get("best", {})
    record = tc.get("record", {})
    return {
        "rating": last.get("rating", 0),
        "best": best.get("rating", 0),
        "wins": record.get("win", 0),
        "losses": record.get("loss", 0),
        "draws": record.get("draw", 0),
    }


def parse_player_data(
    profile: dict, stats: dict | None, num_archives: int, last_game_date: str | None
) -> dict | None:
    try:
        joined = datetime.fromtimestamp(profile.get("joined", 0), tz=timezone.utc)
        last_online = None
        if profile.get("last_online"):
            last_online = datetime.fromtimestamp(profile["last_online"], tz=timezone.utc)

        blitz = parse_stats_for_time_control(stats, "chess_blitz") if stats else {}
        rapid = parse_stats_for_time_control(stats, "chess_rapid") if stats else {}
        bullet = parse_stats_for_time_control(stats, "chess_bullet") if stats else {}
        daily = parse_stats_for_time_control(stats, "chess_daily") if stats else {}

        total_wins = blitz.get("wins", 0) + rapid.get("wins", 0) + bullet.get("wins", 0) + daily.get("wins", 0)
        total_losses = blitz.get("losses", 0) + rapid.get("losses", 0) + bullet.get("losses", 0) + daily.get("losses", 0)
        total_draws = blitz.get("draws", 0) + rapid.get("draws", 0) + bullet.get("draws", 0) + daily.get("draws", 0)
        total_games = total_wins + total_losses + total_draws

        if total_games == 0:
            return None

        formats_played = []
        if blitz.get("rating", 0) > 0:
            formats_played.append("blitz")
        if rapid.get("rating", 0) > 0:
            formats_played.append("rapid")
        if bullet.get("rating", 0) > 0:
            formats_played.append("bullet")
        if daily.get("rating", 0) > 0:
            formats_played.append("daily")

        best_ratings = [blitz.get("best", 0), rapid.get("best", 0), bullet.get("best", 0)]
        highest_rating = max(best_ratings) if best_ratings else 0

        account_age_days = (datetime.now(timezone.utc) - joined).days

        last_game_dt = None
        if last_game_date:
            last_game_dt = pd.to_datetime(last_game_date)

        return {
            "username": profile.get("username", ""),
            "joined": joined.isoformat(),
            "last_online": last_online.isoformat() if last_online else None,
            "country": profile.get("country", "").split("/")[-1] if profile.get("country") else "",
            "status": profile.get("status", ""),
            "is_streamer": profile.get("is_streamer", False),
            "verified": profile.get("verified", False),
            "followers": profile.get("followers", 0),
            "account_age_days": account_age_days,
            "current_rating_blitz": blitz.get("rating", 0),
            "current_rating_rapid": rapid.get("rating", 0),
            "current_rating_bullet": bullet.get("rating", 0),
            "current_rating_daily": daily.get("rating", 0),
            "best_rating_blitz": blitz.get("best", 0),
            "best_rating_rapid": rapid.get("best", 0),
            "best_rating_bullet": bullet.get("best", 0),
            "total_games": total_games,
            "wins": total_wins,
            "losses": total_losses,
            "draws": total_draws,
            "num_formats": len(formats_played),
            "formats_played": ",".join(formats_played),
            "highest_rating": highest_rating,
            "num_archives": num_archives,
            "last_game_date": last_game_dt.strftime("%Y-%m-%d") if last_game_dt else None,
        }
    except Exception:
        return None


def fetch_single_player(username: str) -> dict | None:
    profile = get_player_profile(username)
    if not profile:
        return None

    stats = get_player_stats(username)
    time.sleep(SLEEP_BETWEEN_REQUESTS)

    archives = get_player_archives(username)

    last_game_date = None
    if archives:
        last_url = archives[-1]
        last_game_data = fetch_json(last_url)
        if last_game_data and "games" in last_game_data and last_game_data["games"]:
            games = last_game_data["games"]
            last_end_time = max(g.get("end_time", 0) for g in games)
            last_game_date = datetime.fromtimestamp(last_end_time, tz=timezone.utc).strftime("%Y-%m-%d")

    return parse_player_data(profile, stats, len(archives), last_game_date)


def fetch_all_data(max_players: int = 500) -> pd.DataFrame:
    usernames = set()

    # Top 20 biggest clubs - enough to get 500+ unique players
    top_clubs = [
        "chess-com-developer-community", "world-chess-champions",
        "chess-british", "chess-brazil", "team-usa", "chess-india",
        "chess-germany", "chess-spain", "chess-france", "chess-italy",
        "chess-argentina", "chess-colombia", "chess-mexico", "chess-turkey",
        "chess-poland", "chess-netherlands", "chess-canada", "chess-australia",
        "chess-philippines", "chess-indonesia",
    ]

    for club in top_clubs:
        data = fetch_json(f"{BASE_URL}/club/{club}/members")
        if data and "all_time" in data:
            for member in data["all_time"][:100]:
                usernames.add(member["username"].lower())
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    extra_players = [
        "hikaru", "magnuscarlsen", "firouzja2003", "gukesh_d",
        "rpragchess", "FabianoCaruana", "DanielNaroditsky", "gothamchess",
        "annarudolf", "bortnyk", "penguingm1", "opperwezen", "erik",
    ]
    for p in extra_players:
        usernames.add(p.lower())

    print(f"Found {len(usernames)} unique usernames to scrape")

    records = []
    scraped = 0

    for username in usernames:
        if scraped >= max_players:
            break

        profile = get_player_profile(username)
        if not profile:
            continue

        stats = get_player_stats(username)
        archives = get_player_archives(username)
        time.sleep(SLEEP_BETWEEN_REQUESTS)

        last_game_date = None
        if archives:
            last_url = archives[-1]
            last_game_data = fetch_json(last_url)
            if last_game_data and "games" in last_game_data and last_game_data["games"]:
                games = last_game_data["games"]
                last_end_time = max(g.get("end_time", 0) for g in games)
                last_game_date = datetime.fromtimestamp(last_end_time, tz=timezone.utc).strftime("%Y-%m-%d")

        record = parse_player_data(profile, stats, len(archives), last_game_date)
        if record:
            records.append(record)
            scraped += 1

        if scraped % 100 == 0 and scraped > 0:
            print(f"  Progress: {scraped} players saved")
            os.makedirs("data/raw", exist_ok=True)
            pd.DataFrame(records).to_csv("data/raw/checkpoint.csv", index=False)

    df = pd.DataFrame(records)
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/players_data.csv", index=False)
    print(f"Done! Saved {len(df)} players to data/raw/players_data.csv")
    return df


if __name__ == "__main__":
    fetch_all_data(max_players=500)
