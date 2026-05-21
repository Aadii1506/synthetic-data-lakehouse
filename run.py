#!/usr/bin/env python
"""
Central orchestrator — run the entire lakehouse stack with one command.

Usage:
  python run.py                    # Full run (fetch -> ETL -> synthetic -> results)
  python run.py --with-docker      # Also start Docker (Airflow, Ollama, Dashboard, DB)
  python run.py --with-dashboard   # Open Streamlit dashboard when done
  python run.py --source kaggle    # Use Kaggle instead of OpenAPI
  python run.py --help

Windows shortcut:
  .\\run.ps1
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _venv_python() -> Path:
    if sys.platform == "win32":
        candidate = PROJECT_ROOT / "etl_env" / "Scripts" / "python.exe"
    else:
        candidate = PROJECT_ROOT / "etl_env" / "bin" / "python"
    return candidate if candidate.exists() else Path(sys.executable)


def _run_step(title: str, cmd: list[str], env: dict | None = None, cwd: Path | None = None) -> None:
    print(f"\n{'=' * 70}")
    print(f"  STEP: {title}")
    print(f"{'=' * 70}")
    print(f"  > {' '.join(str(c) for c in cmd)}\n")
    merged = os.environ.copy()
    if env:
        merged.update(env)
    result = subprocess.run(cmd, cwd=cwd or PROJECT_ROOT, env=merged)
    if result.returncode != 0:
        raise SystemExit(f"Step failed: {title} (exit {result.returncode})")


def _docker_available() -> bool:
    return shutil.which("docker") is not None


def _compose_file() -> Path:
    return PROJECT_ROOT / "docker" / "docker-compose.yml"


def _ensure_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    example = PROJECT_ROOT / ".env.example"
    if not env_path.exists() and example.exists():
        shutil.copy(example, env_path)
        print("Created .env from .env.example")


def _load_env() -> None:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")


def _wait_postgres(host: str = "localhost", port: int | None = None, timeout: int = 60) -> bool:
    import socket

    port = port or int(os.getenv("SOURCE_DB_PORT", "5433"))
    print(f"Waiting for Source Postgres at {host}:{port}...")
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection((host, port), timeout=2):
                print("  Source Postgres is up.")
                return True
        except OSError:
            time.sleep(3)
    print(f"  WARNING: Source Postgres not ready after {timeout}s")
    return False


def _wait_http(name: str, url: str, timeout: int = 300) -> bool:
    import httpx

    print(f"Waiting for {name} at {url}...")
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = httpx.get(url, timeout=5)
            if r.status_code < 500:
                print(f"  {name} is up.")
                return True
        except Exception:
            pass
        time.sleep(3)
    print(f"  WARNING: {name} not ready after {timeout}s")
    return False


def _start_docker() -> None:
    if not _docker_available():
        print("Docker not found — skipping container startup.")
        print("Ensure Ollama is running: ollama serve")
        return
    compose = _compose_file()
    _run_step(
        "Start Docker stack (Airflow, Ollama, Postgres, Dashboard)",
        ["docker", "compose", "-f", str(compose), "up", "-d", "--build"],
    )
    _wait_http("Ollama", "http://localhost:11434/api/tags", timeout=180)
    _wait_http("Airflow", "http://localhost:8080/health", timeout=120)


def _wait_ollama(python: Path, base_url: str) -> None:
    _run_step(
        "Wait for Ollama",
        [str(python), str(PROJECT_ROOT / "scripts" / "wait_for_ollama.py"), base_url],
        env={"OLLAMA_WAIT_SECONDS": "300"},
    )


def _fetch_data(
    python: Path, source: str | None, load_postgres: bool, run_date: str
) -> None:
    cmd = [str(python), str(PROJECT_ROOT / "scripts" / "fetch_real_data.py"), "--date", run_date]
    if source:
        cmd.extend(["--source", source])
    if not load_postgres:
        cmd.append("--no-postgres")
    _run_step(f"Fetch real data ({source or 'from .env'})", cmd)


def _run_pipeline(
    python: Path, source: str | None, skip_fetch: bool, skip_sdv: bool, run_date: str
) -> None:
    cmd = [str(python), str(PROJECT_ROOT / "scripts" / "run_local_pipeline.py"), "--date", run_date]
    if source:
        cmd.extend(["--source", source])
    if skip_fetch:
        cmd.append("--skip-fetch")
    if skip_sdv:
        cmd.append("--skip-sdv")
    _run_step("Run ETL + Ollama + Synthetic pipeline", cmd)


def _show_results(python: Path) -> None:
    _run_step("Show results summary", [str(python), str(PROJECT_ROOT / "scripts" / "show_results.py")])


def _start_dashboard(python: Path, open_browser: bool) -> subprocess.Popen | None:
    print(f"\n{'=' * 70}")
    print("  STEP: Start Streamlit dashboard (background)")
    print(f"{'=' * 70}")
    proc = subprocess.Popen(
        [
            str(python),
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "dashboard" / "app.py"),
            "--server.port=8501",
            "--server.headless=true",
        ],
        cwd=PROJECT_ROOT,
        env=os.environ.copy(),
    )
    time.sleep(4)
    if open_browser:
        webbrowser.open("http://localhost:8501")
    return proc


def _print_finish(dashboard_proc: subprocess.Popen | None, with_docker: bool) -> None:
    print(f"\n{'=' * 70}")
    print("  ALL DONE — open in your browser")
    print(f"{'=' * 70}")
    if with_docker:
        print("  Airflow:     http://localhost:8080     (admin / admin)")
    print("  Dashboard:   http://localhost:8501")
    print("  Ollama:      http://localhost:11434")
    if with_docker:
        print("  Source DB:   localhost:5433")
    print(f"\n  Data folder: {PROJECT_ROOT / 'data'}")
    print(f"  Gold file:   {PROJECT_ROOT / 'data' / 'gold' / 'customer_360' / 'latest.parquet'}")
    if dashboard_proc:
        print("\n  Dashboard is running in the background. Press Ctrl+C to stop it.")
    print(f"{'=' * 70}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full Synthetic Data Lakehouse pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--with-docker",
        action="store_true",
        help="Start Docker Compose (Airflow, Ollama, Postgres, Dashboard)",
    )
    parser.add_argument(
        "--with-dashboard",
        action="store_true",
        help="Start Streamlit dashboard at end (http://localhost:8501)",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open Airflow + Dashboard URLs in browser when ready",
    )
    parser.add_argument("--source", choices=["openapi", "kaggle", "postgres"], default=None)
    parser.add_argument("--skip-fetch", action="store_true", help="Use existing landing data")
    parser.add_argument("--skip-sdv", action="store_true", help="Skip synthetic generation")
    parser.add_argument("--skip-docker", action="store_true", help="Never start Docker")
    parser.add_argument("--no-postgres", action="store_true", help="Do not load source DB")
    parser.add_argument("--date", default=datetime.utcnow().strftime("%Y-%m-%d"))
    args = parser.parse_args()

    _ensure_env()
    _load_env()

    python = _venv_python()
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    os.environ["OLLAMA_MOCK"] = "false"
    if args.source:
        os.environ["DATA_SOURCE"] = args.source

    print(f"\nSynthetic Data Lakehouse — full run")
    print(f"  Python:  {python}")
    print(f"  Source:  {args.source or os.getenv('DATA_SOURCE', 'openapi')}")
    print(f"  Ollama:  {ollama_url}")
    print(f"  Date:    {args.date}")

    with_docker = args.with_docker and not args.skip_docker

    try:
        if with_docker:
            _start_docker()
            _wait_postgres()
        else:
            _wait_ollama(python, ollama_url)

        if not args.skip_fetch:
            # Only load Postgres when Docker is up, or user explicitly enabled it in .env
            load_pg = not args.no_postgres and (
                with_docker
                or os.getenv("LOAD_POSTGRES_AFTER_FETCH", "false").lower() in ("1", "true", "yes")
            )
            _fetch_data(python, args.source, load_pg, args.date)

        _run_pipeline(python, args.source, skip_fetch=True, skip_sdv=args.skip_sdv, run_date=args.date)
        _show_results(python)

        dash_proc = None
        if args.with_dashboard:
            dash_proc = _start_dashboard(python, open_browser=args.open_browser)
        elif args.open_browser:
            if with_docker:
                webbrowser.open("http://localhost:8080")
            webbrowser.open("http://localhost:8501")

        _print_finish(dash_proc, with_docker)

        if dash_proc:
            try:
                dash_proc.wait()
            except KeyboardInterrupt:
                dash_proc.terminate()
                print("Dashboard stopped.")

    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)


if __name__ == "__main__":
    main()
