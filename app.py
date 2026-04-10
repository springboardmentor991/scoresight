from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

app = Flask(__name__)

feature_names: List[str] = joblib.load(MODELS_DIR / "feature_names.pkl")
label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")
scaler = joblib.load(MODELS_DIR / "scaler.pkl")

best_model_files = sorted(MODELS_DIR.glob("best_model_*.pkl"))
if not best_model_files:
    raise FileNotFoundError("No model artifact found matching models/best_model_*.pkl")
latest_model_file = max(best_model_files, key=lambda p: p.stat().st_mtime)
model = joblib.load(latest_model_file)


def _normalize_key(value: str) -> str:
    return "".join(ch for ch in str(value).lower().strip() if ch.isalnum())


def _safe_float(value: object, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _load_match_data() -> pd.DataFrame:
    candidate_files = [
        BASE_DIR / "data" / "processed_matches_with_berrar_pi_ratings.csv",
        BASE_DIR / "data" / "processed_matches_with_pi_ratings.csv",
        BASE_DIR / "data" / "processed_matches_with_elo.csv",
        BASE_DIR / "data" / "processed_matches.csv",
    ]

    for file_path in candidate_files:
        if file_path.exists():
            df = pd.read_csv(file_path)
            required = {"HomeTeam", "AwayTeam", "FTHG", "FTAG"}
            if required.issubset(df.columns):
                return df

    raise FileNotFoundError(
        "Could not find a processed matches file with HomeTeam/AwayTeam/FTHG/FTAG columns."
    )


def _load_player_profiles() -> Dict[str, Dict[str, object]]:
    player_stats_dir = BASE_DIR / "data" / "players" / "player_stats"
    shooting_stats_dir = BASE_DIR / "data" / "players" / "shooting_stats"

    if not player_stats_dir.exists() or not shooting_stats_dir.exists():
        return {}

    stats_frames: List[pd.DataFrame] = []
    for stats_file in sorted(player_stats_dir.glob("*.xlsx")):
        try:
            stats_df = pd.read_excel(stats_file)
        except Exception:
            continue

        required_columns = {"Player", "Squad", "Season", "90s", "Gls", "Ast"}
        if not required_columns.issubset(stats_df.columns):
            continue

        stats_frames.append(
            stats_df[["Player", "Squad", "Season", "90s", "Gls", "Ast"]].copy()
        )

    shooting_frames: List[pd.DataFrame] = []
    for shooting_file in sorted(shooting_stats_dir.glob("*.xlsx")):
        try:
            shooting_df = pd.read_excel(shooting_file)
        except Exception:
            continue

        required_columns = {"Player", "Squad", "Season", "Sh/90"}
        if not required_columns.issubset(shooting_df.columns):
            continue

        shooting_frames.append(
            shooting_df[["Player", "Squad", "Season", "Sh/90"]].copy()
        )

    if not stats_frames:
        return {}

    players = pd.concat(stats_frames, ignore_index=True)
    players["90s"] = pd.to_numeric(players["90s"], errors="coerce").fillna(0)
    players["Gls"] = pd.to_numeric(players["Gls"], errors="coerce").fillna(0)
    players["Ast"] = pd.to_numeric(players["Ast"], errors="coerce").fillna(0)

    players["Gls_per90"] = players.apply(
        lambda row: row["Gls"] / row["90s"] if row["90s"] > 0 else 0.0,
        axis=1,
    )
    players["Ast_per90"] = players.apply(
        lambda row: row["Ast"] / row["90s"] if row["90s"] > 0 else 0.0,
        axis=1,
    )

    if shooting_frames:
        shooting = pd.concat(shooting_frames, ignore_index=True)
        shooting["Sh/90"] = pd.to_numeric(shooting["Sh/90"], errors="coerce").fillna(0)
        players = players.merge(
            shooting,
            on=["Player", "Squad", "Season"],
            how="left",
        )
    else:
        players["Sh/90"] = 0.0

    players["Sh/90"] = pd.to_numeric(players["Sh/90"], errors="coerce").fillna(0)
    players["Season"] = players["Season"].astype(str)

    # Keep the latest season row for each player to represent current form.
    latest_players = (
        players.sort_values("Season")
        .groupby("Player", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    profiles: Dict[str, Dict[str, object]] = {}
    for _, row in latest_players.iterrows():
        player_name = str(row["Player"]).strip()
        profiles[_normalize_key(player_name)] = {
            "player": player_name,
            "squad": str(row["Squad"]).strip(),
            "gls_per90": _safe_float(row["Gls_per90"]),
            "ast_per90": _safe_float(row["Ast_per90"]),
            "sh_per90": _safe_float(row["Sh/90"]),
        }

    return profiles


MATCH_DF = _load_match_data()
LEAGUE_AVG_HOME_GOALS = float(pd.to_numeric(MATCH_DF["FTHG"], errors="coerce").fillna(0).mean())
LEAGUE_AVG_AWAY_GOALS = float(pd.to_numeric(MATCH_DF["FTAG"], errors="coerce").fillna(0).mean())

TEAM_NAME_INDEX = {
    _normalize_key(team): team
    for team in sorted(set(MATCH_DF["HomeTeam"].dropna()) | set(MATCH_DF["AwayTeam"].dropna()))
}

TEAM_ALIASES = {
    "manchestercity": "Man City",
    "mancity": "Man City",
    "manchesterunited": "Man United",
    "manutd": "Man United",
    "manunited": "Man United",
    "newcastleunited": "Newcastle",
    "tottenhamhotspur": "Tottenham",
    "spurs": "Tottenham",
    "wolverhamptonwanderers": "Wolves",
    "westhamunited": "West Ham",
    "brightonandhovealbion": "Brighton",
    "nottinghamforest": "Nott'm Forest",
    "nottmforest": "Nott'm Forest",
}

PLAYER_PROFILES = _load_player_profiles()


def _resolve_team_name(value: str) -> str | None:
    normalized = _normalize_key(value)
    if normalized in TEAM_NAME_INDEX:
        return TEAM_NAME_INDEX[normalized]

    alias_match = TEAM_ALIASES.get(normalized)
    if alias_match:
        return alias_match

    return None


def _team_scored_and_conceded(df: pd.DataFrame, team_name: str) -> tuple[float, float]:
    home_df = df[df["HomeTeam"] == team_name]
    away_df = df[df["AwayTeam"] == team_name]

    scored = pd.concat(
        [
            pd.to_numeric(home_df["FTHG"], errors="coerce"),
            pd.to_numeric(away_df["FTAG"], errors="coerce"),
        ],
        ignore_index=True,
    ).dropna()

    conceded = pd.concat(
        [
            pd.to_numeric(home_df["FTAG"], errors="coerce"),
            pd.to_numeric(away_df["FTHG"], errors="coerce"),
        ],
        ignore_index=True,
    ).dropna()

    scored_avg = float(scored.mean()) if not scored.empty else LEAGUE_AVG_HOME_GOALS
    conceded_avg = float(conceded.mean()) if not conceded.empty else LEAGUE_AVG_AWAY_GOALS
    return scored_avg, conceded_avg


def _head_to_head_goals(df: pd.DataFrame, team_name: str, opponent_name: str) -> tuple[float, float]:
    h2h = df[
        ((df["HomeTeam"] == team_name) & (df["AwayTeam"] == opponent_name))
        | ((df["HomeTeam"] == opponent_name) & (df["AwayTeam"] == team_name))
    ]

    if h2h.empty:
        return LEAGUE_AVG_HOME_GOALS, LEAGUE_AVG_AWAY_GOALS

    team_goals: List[float] = []
    opponent_goals: List[float] = []

    for _, row in h2h.iterrows():
        if row["HomeTeam"] == team_name:
            team_goals.append(_safe_float(row["FTHG"]))
            opponent_goals.append(_safe_float(row["FTAG"]))
        else:
            team_goals.append(_safe_float(row["FTAG"]))
            opponent_goals.append(_safe_float(row["FTHG"]))

    return (
        float(sum(team_goals) / len(team_goals)) if team_goals else LEAGUE_AVG_HOME_GOALS,
        float(sum(opponent_goals) / len(opponent_goals)) if opponent_goals else LEAGUE_AVG_AWAY_GOALS,
    )


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/meta")
def meta():
    return jsonify(
        {
            "models": ["XGBoost"],
            "feature_names": feature_names,
            "classes": list(label_encoder.classes_),
        }
    )


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    features = payload.get("features", {})

    missing_or_bad: List[str] = []
    ordered_values: List[float] = []

    # Enforce model training feature order so inference shape remains stable.
    for feature in feature_names:
        raw_value = features.get(feature, 0)
        try:
            ordered_values.append(float(raw_value))
        except (TypeError, ValueError):
            missing_or_bad.append(feature)
            ordered_values.append(0.0)

    if missing_or_bad:
        return jsonify(
            {
                "error": "Some features are not valid numbers.",
                "invalid_features": missing_or_bad,
            }
        ), 400

    input_df = pd.DataFrame([ordered_values], columns=feature_names).astype(float)
    input_scaled = scaler.transform(input_df)

    prediction_index = int(model.predict(input_scaled)[0])
    prediction_label = str(label_encoder.classes_[prediction_index])

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_scaled)[0]
        class_probabilities = {
            str(label_encoder.classes_[i]): round(float(prob) * 100, 2)
            for i, prob in enumerate(probabilities)
        }
        confidence = class_probabilities[prediction_label]
    else:
        class_probabilities = {}
        confidence = None

    return jsonify(
        {
            "prediction": prediction_label,
            "confidence": confidence,
            "class_probabilities": class_probabilities,
        }
    )


@app.post("/api/predict-score")
def predict_score():
    payload = request.get_json(silent=True) or {}
    player_name = str(payload.get("player_name", "")).strip()
    team_name_raw = str(payload.get("team_name", "")).strip()
    opponent_name_raw = str(payload.get("opponent_name", "")).strip()

    if not player_name or not team_name_raw or not opponent_name_raw:
        return jsonify({"error": "player_name, team_name and opponent_name are required."}), 400

    team_name = _resolve_team_name(team_name_raw)
    opponent_name = _resolve_team_name(opponent_name_raw)

    if not team_name:
        return jsonify({"error": f"Unknown team: {team_name_raw}"}), 400
    if not opponent_name:
        return jsonify({"error": f"Unknown opponent team: {opponent_name_raw}"}), 400
    if team_name == opponent_name:
        return jsonify({"error": "team_name and opponent_name must be different."}), 400

    team_scored_avg, team_conceded_avg = _team_scored_and_conceded(MATCH_DF, team_name)
    opp_scored_avg, opp_conceded_avg = _team_scored_and_conceded(MATCH_DF, opponent_name)
    h2h_team_avg, h2h_opp_avg = _head_to_head_goals(MATCH_DF, team_name, opponent_name)

    expected_team_goals = (
        (0.45 * team_scored_avg) + (0.35 * opp_conceded_avg) + (0.20 * h2h_team_avg)
    )
    expected_opponent_goals = (
        (0.45 * opp_scored_avg) + (0.35 * team_conceded_avg) + (0.20 * h2h_opp_avg)
    )

    player_profile = PLAYER_PROFILES.get(_normalize_key(player_name))
    player_found_for_team = False
    player_impact = 0.0

    if player_profile:
        player_squad = str(player_profile.get("squad", "")).strip()
        resolved_player_squad = _resolve_team_name(player_squad) or player_squad
        player_found_for_team = _normalize_key(resolved_player_squad) == _normalize_key(team_name)
        if player_found_for_team:
            player_impact = (
                (0.18 * _safe_float(player_profile.get("gls_per90")))
                + (0.12 * _safe_float(player_profile.get("ast_per90")))
                + (0.03 * _safe_float(player_profile.get("sh_per90")))
            )
            player_impact = max(-0.2, min(0.7, player_impact))
            expected_team_goals += player_impact

    expected_team_goals = max(0.0, min(8.0, expected_team_goals))
    expected_opponent_goals = max(0.0, min(8.0, expected_opponent_goals))

    predicted_team_score = int(round(expected_team_goals))
    predicted_opponent_score = int(round(expected_opponent_goals))

    return jsonify(
        {
            "player": player_name,
            "team": team_name,
            "opponent": opponent_name,
            "predicted_score": f"{predicted_team_score}-{predicted_opponent_score}",
            "team_goals": predicted_team_score,
            "opponent_goals": predicted_opponent_score,
            "expected_team_goals": round(expected_team_goals, 2),
            "expected_opponent_goals": round(expected_opponent_goals, 2),
            "player_impact": round(player_impact, 3),
            "player_found_for_team": player_found_for_team,
            "player_found": player_profile is not None,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
