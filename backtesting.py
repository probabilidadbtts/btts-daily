"""
Backtesting del modelo BTTS sobre partidos terminados.

La predicción de cada partido usa únicamente historiales anteriores al inicio
 del partido para evitar fuga de información. El informe JSON se genera incluso
cuando no hay partidos con datos suficientes para predecir.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Optional

from btts_analyzer import compute_h2h, compute_team_form, predict_btts
from thestatsapi_client import TheStatsAPIClient, TheStatsAPIError

logger = logging.getLogger("backtesting")
REPORT_DIR = "reportes"
EPS = 1e-15


def regulation_score(match: dict) -> tuple[Optional[int], Optional[int]]:
    score = match.get("score") or {}
    regulation = score.get("regulation") or {}
    home = regulation.get("home", score.get("home"))
    away = regulation.get("away", score.get("away"))
    if home is None or away is None:
        return None, None
    return int(home), int(away)


def history_before(history: list[dict], before_date: str) -> list[dict]:
    return [match for match in history if (match.get("utc_date") or "") < before_date]


def run_backtest(
    client: TheStatsAPIClient,
    days: int = 7,
    competition_id: Optional[str] = None,
    max_matches: Optional[int] = None,
) -> dict:
    today = datetime.now(timezone.utc).date()
    date_from = (today - timedelta(days=days)).isoformat()
    date_to = today.isoformat()
    competitions: dict[str, str] = {}
    try:
        competitions = {c["id"]: c["name"] for c in client.get_competitions()}
    except (TheStatsAPIError, KeyError, TypeError) as exc:
        logger.warning("No se pudieron cargar las competiciones: %s", exc)

    finished = client.get_matches(date_from=date_from, date_to=date_to, status="finished")
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "days": days,
        "period_from": date_from,
        "period_to": date_to,
        "competition_filter": competition_id,
        "matches": [],
        "total_finished": len(finished),
        "total_considered": 0,
        "predicted": 0,
        "excluded_no_data": 0,
        "hits": 0,
        "misses": 0,
        "hit_pct": None,
        "pred_yes": 0,
        "pred_yes_hits": 0,
        "pred_no": 0,
        "pred_no_hits": 0,
        "by_confidence": {},
        "by_competition": {},
        "brier_score": None,
        "log_loss": None,
        "calibration": {},
    }

    histories: dict[str, list[dict]] = {}

    def get_history(team_id: str) -> list[dict]:
        if team_id not in histories:
            try:
                histories[team_id] = client.get_matches(
                    team_id=team_id, status="finished", per_page=100
                )
            except TheStatsAPIError as exc:
                logger.warning("Historial de %s no disponible: %s", team_id, exc)
                histories[team_id] = []
        return histories[team_id]

    considered = 0
    brier_values: list[float] = []
    loss_values: list[float] = []
    buckets: dict[str, dict] = {}
    for match in sorted(finished, key=lambda item: item.get("utc_date", "")):
        comp_id = match.get("competition_id", "")
        if competition_id and comp_id != competition_id:
            continue
        if max_matches is not None and considered >= max_matches:
            break
        considered += 1
        report["total_considered"] += 1

        hg, ag = regulation_score(match)
        home = match.get("home_team") or {}
        away = match.get("away_team") or {}
        home_id, away_id = home.get("id", ""), away.get("id", "")
        date = match.get("utc_date", "")
        try:
            home_history = history_before(get_history(home_id), date)
            away_history = history_before(get_history(away_id), date)
            home_form = compute_team_form(home_history, home_id, home.get("name", "?"), "home")
            away_form = compute_team_form(away_history, away_id, away.get("name", "?"), "away")
            h2h = compute_h2h(home_history, home_id, away_id)
            prediction = predict_btts(home_form, away_form, h2h, None, None)
        except Exception:
            logger.exception("Error al calcular el partido %s", match.get("id"))
            prediction = None

        if hg is None or ag is None or prediction is None:
            report["excluded_no_data"] += 1
            continue

        real = "BTTS YES" if hg > 0 and ag > 0 else "BTTS NO"
        hit = prediction.prediction == real
        probability = prediction.model_prob
        p = max(0.0, min(1.0, (probability if probability is not None else 50.0) / 100.0))
        y = int(real == "BTTS YES")
        brier = round((p - y) ** 2, 4)
        actual_probability = max(min(p if y else 1.0 - p, 1.0 - EPS), EPS)
        log_loss = round(-math.log(actual_probability), 4)
        item = {
            "match_id": match.get("id", ""), "date": date,
            "competition_id": comp_id, "competition_name": competitions.get(comp_id),
            "home": home.get("name", "?"), "away": away.get("name", "?"),
            "score": f"{hg} - {ag}", "real_btts": real,
            "prediction": prediction.prediction, "confidence": prediction.confidence,
            "hit": hit, "justification": prediction.justification,
            "model_prob": probability, "brier": brier, "log_loss": log_loss,
        }
        report["matches"].append(item)
        brier_values.append(brier)
        loss_values.append(log_loss)
        side = "yes" if prediction.prediction == "BTTS YES" else "no"
        report[f"pred_{side}"] += 1
        report[f"pred_{side}_hits"] += int(hit)
        confidence = report["by_confidence"].setdefault(prediction.confidence, {"n": 0, "hits": 0})
        confidence["n"] += 1
        confidence["hits"] += int(hit)
        comp_name = competitions.get(comp_id) or comp_id or "Desconocida"
        comp = report["by_competition"].setdefault(comp_name, {"n": 0, "hits": 0})
        comp["n"] += 1
        comp["hits"] += int(hit)
        if probability is not None:
            bucket_index = min(int(p * 10), 9)
            bucket_key = f"{bucket_index * 10}-{(bucket_index + 1) * 10}"
            bucket = buckets.setdefault(bucket_key, {"n": 0, "sum_p": 0.0, "sum_y": 0})
            bucket["n"] += 1
            bucket["sum_p"] += p
            bucket["sum_y"] += y

    report["predicted"] = len(report["matches"])
    report["hits"] = sum(item["hit"] for item in report["matches"])
    report["misses"] = report["predicted"] - report["hits"]
    if report["predicted"]:
        report["hit_pct"] = round(100 * report["hits"] / report["predicted"], 1)
    for stats in (*report["by_confidence"].values(), *report["by_competition"].values()):
        stats["pct"] = round(100 * stats["hits"] / stats["n"], 1) if stats["n"] else None
    if brier_values:
        report["brier_score"] = round(sum(brier_values) / len(brier_values), 4)
        report["log_loss"] = round(sum(loss_values) / len(loss_values), 4)
    for key, bucket in buckets.items():
        report["calibration"][key] = {
            "n": bucket["n"],
            "mean_prob": round(100 * bucket["sum_p"] / bucket["n"], 1),
            "observed": round(100 * bucket["sum_y"] / bucket["n"], 1),
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtesting BTTS sobre partidos recientes")
    parser.add_argument("--days", type=int, default=7, help="Días hacia atrás (1-90)")
    parser.add_argument("--competition", default=None, help="Filtrar por competition_id")
    parser.add_argument("--max", type=int, default=None, help="Máximo de partidos a considerar")
    args = parser.parse_args()
    if not 1 <= args.days <= 90:
        parser.error("--days debe estar entre 1 y 90")
    if args.max is not None and args.max < 1:
        parser.error("--max debe ser un entero positivo")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        client = TheStatsAPIClient()
        report = run_backtest(client, args.days, args.competition, args.max)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except TheStatsAPIError as exc:
        logger.error("No se pudieron obtener partidos para el backtest: %s", exc)
        return 1

    os.makedirs(REPORT_DIR, exist_ok=True)
    path = os.path.join(REPORT_DIR, f"backtest_{datetime.now(timezone.utc).date().isoformat()}.json")
    with open(path, "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(f"Backtest: {report['predicted']} predicciones de {report['total_considered']} partidos considerados; informe: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
