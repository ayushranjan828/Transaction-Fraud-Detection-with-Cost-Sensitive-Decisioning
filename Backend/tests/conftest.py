import os

# Keep tests in memory: /reset (called before every test) would otherwise clear the Postgres table.
# Set before app.config is imported; load_dotenv(override=False) leaves an existing value alone.
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", "")
os.environ["GROK"] = ""            # never call the real Grok API from tests
os.environ.pop("GROK_API_KEY", None)
