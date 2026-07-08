import os
from pathlib import Path

from dotenv import load_dotenv
from mlflow.genai.agent_server import AgentServer, setup_mlflow_git_based_version_tracking
from fastapi import Request
from fastapi.responses import JSONResponse, FileResponse
from agent_server.eda_prompts import SAMPLE_USER_PROMPTS, SYSTEM_PROMPT

# Create charts directory for serving generated visualizations
CHARTS_DIR = "/tmp/charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

# Load env vars from .env ONLY for local development.
# In deployed Databricks Apps, OAuth credentials (CLIENT_ID/SECRET) are injected by the platform.
# Using override=True in that scenario would conflict with platform-provided auth.
_is_deployed = bool(os.environ.get("DATABRICKS_CLIENT_ID"))
if not _is_deployed:
    load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

# Need to import the agent to register the functions with the server
import agent_server.agent  # noqa: E402

agent_server = AgentServer("ResponsesAgent", enable_chat_proxy=True)
# Define the app as a module level variable to enable multiple workers
app = agent_server.app  # noqa: F841


# ---------------------------------------------------------------------------
# Chart image serving — explicit route (more reliable than StaticFiles mount
# with AgentServer's catch-all routing)
# ---------------------------------------------------------------------------

@app.get("/charts/{filename}")
def serve_chart(filename: str):
    """Serve generated chart images from /tmp/charts/."""
    file_path = os.path.join(CHARTS_DIR, filename)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="image/png")
    # Return list of available charts for debugging
    available = os.listdir(CHARTS_DIR) if os.path.isdir(CHARTS_DIR) else []
    return JSONResponse(
        {"error": f"Chart '{filename}' not found", "available_charts": available[:20]},
        status_code=404,
    )


@app.get("/charts")
def list_charts():
    """Debug endpoint: list all generated chart images."""
    charts = os.listdir(CHARTS_DIR) if os.path.isdir(CHARTS_DIR) else []
    return JSONResponse({"charts": charts, "count": len(charts)})


# Simple helper endpoints to expose sample prompts and the system prompt to the UI.
@app.get("/sample_prompts")
def _sample_prompts():
    return JSONResponse({"prompts": SAMPLE_USER_PROMPTS})


@app.get("/system_prompt")
def _system_prompt():
    return JSONResponse({"system_prompt": SYSTEM_PROMPT})

setup_mlflow_git_based_version_tracking()


def main():
    agent_server.run(app_import_string="agent_server.start_server:app")
