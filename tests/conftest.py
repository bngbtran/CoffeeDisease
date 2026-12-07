"""Tests never call a real LLM: real env vars win over .env, so pin the provider before api.main loads it."""

import os

os.environ["LLM_PROVIDER"] = "none"
