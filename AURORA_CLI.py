#!/usr/bin/env python3
"""
AURORA CLI — command-line client for the molecule generation API.

Run with no arguments for a quick intro, or use --help for full usage.

Requires: pip install requests
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

SCRIPT_NAME = "AURORA_CLI.py"

try:
    import requests
except ImportError:
    print("Error: requests is required. Install with: pip install requests", file=sys.stderr)
    print(f"Tip: run  python {SCRIPT_NAME} --help  for usage.", file=sys.stderr)
    sys.exit(1)

DEFAULT_BASE_URL = os.environ.get("MOLGEN_BASE_URL", "https://aurora.raylab.iiitd.edu.in")


def print_help_hint() -> None:
    print(f"Not sure about an option? Run:  python {SCRIPT_NAME} --help")


def print_intro() -> None:
    print("AURORA CLI — molecule generation from the command line")
    print()
    print("Required: --smiles1, --smiles2, --database (zinc|chembl), --tanimoto (0.0–1.0)")
    print("Also set your API key:  export MOLGEN_API_KEY=\"your-key\"  or use  --api-key")
    print()
    print("Quick example:")
    print(f'  python {SCRIPT_NAME} --smiles1 "CCO" --smiles2 "CCN" --database zinc --tanimoto 0.8')
    print()
    print_help_hint()


def build_payload(args: argparse.Namespace) -> dict:
    payload: dict = {
        "smiles1": args.smiles1.strip(),
        "smiles2": args.smiles2.strip(),
        "api_key": args.api_key.strip(),
        "DATABASE": args.database.lower(),
        "TANIMOTO": float(args.tanimoto),
    }

    optional_fields = {
        "beam_size": "BEAM_SIZE",
        "epsilon": "EPSILON",
        "rank_cutoff": "RANK_CUTOFF",
        "max_steps": "MAX_STEPS",
        "sim_threshold": "SIM_THRESHOLD",
        "alpha": "ALPHA",
        "beta": "BETA",
        
    }

    for attr, json_key in optional_fields.items():
        value = getattr(args, attr)
        if value is not None:
            payload[json_key] = value

    return payload


def check_health(base_url: str) -> None:
    url = f"{base_url.rstrip('/')}/healthz"
    try:
        resp = requests.get(url, timeout=15)
    except requests.RequestException as exc:
        print(f"Health check failed: cannot reach {url} ({exc})", file=sys.stderr)
        print_help_hint()
        sys.exit(1)

    if resp.status_code != 200:
        print(f"Health check failed: HTTP {resp.status_code} from {url}", file=sys.stderr)
        print_help_hint()
        sys.exit(1)

    print(f"OK: {url} -> {resp.text[:200]}")


def run_generation(base_url: str, payload: dict, output: Path, extract: bool) -> None:
    url = f"{base_url.rstrip('/')}/generate_molecule"

    print(f"POST {url}")
    print(f"  database: {payload['DATABASE']}, TANIMOTO: {payload['TANIMOTO']}")
    print("  waiting for results (this may take a long time)...")

    try:
        resp = requests.post(
            url,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/zip,application/octet-stream;q=0.8,*/*;q=0.5",
            },
            timeout=None,
        )
    except requests.RequestException as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        print_help_hint()
        sys.exit(1)

    if resp.status_code != 200:
        detail = resp.text
        try:
            detail = json.dumps(resp.json(), indent=2)
        except Exception:
            pass
        print(f"Error HTTP {resp.status_code}:\n{detail}", file=sys.stderr)
        if resp.status_code == 429:
            print("Another job may already be running on the server. Wait and try again.", file=sys.stderr)
        print_help_hint()
        sys.exit(1)

    content_type = resp.headers.get("Content-Type", "")
    if "zip" not in content_type.lower() and not resp.content.startswith(b"PK"):
        print("Expected a ZIP file but got another response:", file=sys.stderr)
        print(resp.text[:500], file=sys.stderr)
        print_help_hint()
        sys.exit(1)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(resp.content)
    print(f"Saved: {output} ({len(resp.content)} bytes)")

    if extract:
        extract_dir = output.with_suffix("")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "r") as zf:
            zf.extractall(extract_dir)
        print(f"Extracted to: {extract_dir}")

    print()
    print("Done. For more options (advanced flags, output path, etc.), run:")
    print(f"  python {SCRIPT_NAME} --help")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=SCRIPT_NAME,
        description="AURORA CLI — request molecule generation from the API.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Environment variables:
  MOLGEN_API_KEY   API key (alternative to --api-key)
  MOLGEN_BASE_URL  Default API base URL (alternative to --base-url)

Database values: zinc, chembl

Run with no arguments for a short introduction.
        """,
    )

    parser.add_argument("--smiles1", required=True, help="First SMILES string")
    parser.add_argument("--smiles2", required=True, help="Second SMILES string")
    parser.add_argument(
        "--database",
        required=True,
        choices=["zinc", "chembl"],
        help="Search database: zinc or chembl",
    )
    parser.add_argument(
        "--tanimoto",
        required=True,
        type=float,
        help="Tanimoto threshold (0.0 to 1.0)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("MOLGEN_API_KEY", ""),
        help="API key from the portal (or set MOLGEN_API_KEY)",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"API base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="molecule_results.zip",
        type=Path,
        help="Output ZIP file path (default: molecule_results.zip)",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract the ZIP after download",
    )
    parser.add_argument(
        "--health-check",
        action="store_true",
        help="Call /healthz before submitting the job",
    )

    adv = parser.add_argument_group("optional advanced parameters")
    adv.add_argument("--beam-size", type=int, dest="beam_size")
    adv.add_argument("--epsilon", type=float)
    adv.add_argument("--rank-cutoff", type=int, dest="rank_cutoff")
    adv.add_argument("--max-steps", type=int, dest="max_steps")
    adv.add_argument("--sim-threshold", type=float, dest="sim_threshold")
    adv.add_argument("--alpha", type=float)
    adv.add_argument("--beta", type=float)
    

    return parser.parse_args()


def main() -> None:
    if len(sys.argv) == 1:
        print_intro()
        sys.exit(0)

    args = parse_args()

    if not args.api_key:
        print("Error: provide --api-key or set MOLGEN_API_KEY", file=sys.stderr)
        print_help_hint()
        sys.exit(1)

    if not (0.0 <= args.tanimoto <= 1.0):
        print("Error: --tanimoto must be between 0.0 and 1.0", file=sys.stderr)
        print_help_hint()
        sys.exit(1)

    if args.health_check:
        check_health(args.base_url)

    payload = build_payload(args)
    run_generation(args.base_url, payload, args.output, args.extract)


if __name__ == "__main__":
    main()
