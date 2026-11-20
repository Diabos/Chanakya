"""
CHANAKYA: AI-Based Cyber-Adversary Forecasting System

Main CLI Entrypoint
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.cli.app import main

if __name__ == "__main__":
    main()
