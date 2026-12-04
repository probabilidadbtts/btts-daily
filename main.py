"""
main.py
-------
Punto de entrada del sistema de análisis diario BTTS.

Uso:
    export THESTATSAPI_API_KEY="tu_api_key"
    pip install -r requirements.txt
    python main.py            # partidos de hoy (UTC)
    python main.py --date 2026-10-22
    python main.py --date 2026-10-22 --log-level DEBUG
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from datetime import date as date_cls

from daily_report import run

logger = logging.getLogger("main")

# Formato estricto YYYY-MM-DD: descarta de entrada cosas como "2026-W49-5"
# (que `date.fromisoformat` acepta en Python 3.11+ pero no queremos aquí).
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _parse_date(raw: str) -> str:
    """Valida `--date`. Lanza argparse.ArgumentTypeError si es inválida,
    lo que hace que argparse muestre un mensaje de uso limpio y salga 2."""
    if not _DATE_RE.match(raw):
        raise argparse.ArgumentTypeError(
            f"formato inválido: {raw!r}. Esperado YYYY-MM-DD"
        )
    try:
        date_cls.fromisoformat(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"fecha inválida: {raw!r} ({exc})") from exc
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Análisis diario BTTS (Both Teams To Score) con TheStatsAPI"
    )
    parser.add_argument(
        "--date", default=None, type=_parse_date,
        help="Fecha a analizar en formato YYYY-MM-DD (por defecto: hoy en UTC)",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Nivel de log (por defecto INFO)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],   # la API no ensucia la salida rich
    )

    logger.info("Iniciando análisis BTTS (fecha=%s)", args.date or "hoy (UTC)")

    try:
        run(date=args.date)
    except KeyboardInterrupt:
        logger.warning("Interrumpido por el usuario")
        return 130                                      # convención POSIX para SIGINT
    except RuntimeError as exc:      # p.ej. falta la API key
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception:
        logger.exception("Fallo inesperado del pipeline")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
