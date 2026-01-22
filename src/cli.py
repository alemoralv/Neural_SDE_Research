"""
Command Line Interface
=======================

CLI entry points for the Neural SDE Research project.
"""

from __future__ import annotations

import sys

from loguru import logger

from src.config import settings


def validate() -> int:
    """
    Run validation checks on the codebase.

    This is the entry point for the `nsde-validate` command.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    import subprocess

    logger.info(f"Validating {settings.project_name}...")

    checks = [
        ("Type checking", ["mypy", "src/", "--ignore-missing-imports"]),
        ("Linting", ["ruff", "check", "src/", "tests/"]),
        ("Tests", ["pytest", "tests/", "-v", "-x"]),
    ]

    failed = []

    for name, cmd in checks:
        logger.info(f"Running {name}...")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                failed.append(name)
                logger.error(f"{name} failed:\n{result.stdout}\n{result.stderr}")
            else:
                logger.success(f"{name} passed")
        except FileNotFoundError:
            logger.warning(f"Skipping {name}: command not found")

    if failed:
        logger.error(f"Validation failed: {', '.join(failed)}")
        return 1

    logger.success("All validation checks passed!")
    return 0


def main() -> None:
    """Main entry point."""
    if len(sys.argv) > 1:
        command = sys.argv[1]
        if command == "validate":
            sys.exit(validate())
        else:
            logger.error(f"Unknown command: {command}")
            sys.exit(1)
    else:
        logger.info(f"Neural SDE Research v{settings.project_name}")
        logger.info("Commands: validate")


if __name__ == "__main__":
    main()
