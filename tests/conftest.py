"""Tests never call a real LLM: real env vars win over .env, so pin the provider before api.main loads it."""

import os

os.environ["LLM_PROVIDER"] = "none"
os.environ["SAM_MODEL_DIR"] = "none"  # SAM (torch) is slow to load; tests use the YOLO segmenter or none
