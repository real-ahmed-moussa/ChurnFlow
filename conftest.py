"""
Pytest configuration: add the project root to sys.path so test files can
import top-level modules (app, feature_engineering, etc.) without installation.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
