# Agent: Architecture, Flow, and File-by-File Map

This document provides an end-to-end, file-to-file understanding of the EDA Agent project in this template. It maps runtime components, where the LLM and prompts are used, how tools (MCP servers and function tools) are wired, evaluation flow, and where to edit common behaviors.

Checklist
- High-level architecture and runtime components
- End-to-end request flow (client → server → agent → LLM/tools → response)
- File-by-file responsibilities and exact pointers
- Where the LLM is configured and invoked
- Where prompts and prompt templates live
- Tool/MCP server wiring and OBO (on-behalf-of) auth
- Evaluation and tracing
- Deployment and local-run hooks
- Quick edit recipes (change model, add prompt, add tool)

1) High-level architecture
- The app is an MLflow `AgentServer` (ResponsesAgent) exposing the Responses-compatible endpoints for non-streaming (`@invoke`) and streaming (`@stream`) requests.
- Agent logic is implemented using the OpenAI Agents SDK (`agents.Agent`, `Runner`, `function_tool`) and the Databricks OpenAI client (so model calls go to Databricks-hosted models).
- Tools are either local Python `@function_tool`s or hosted MCP servers (system.ai, UC functions, Genie) accessed via MCP server clients.
- MLflow tracing is enabled (model autolog + traces) so calls and tool usage are recorded.

2) Start / run / deploy overview
- Local dev: `uv run start-app` (script: `scripts/start_app.py`) — starts the backend (`uv run start-server`) and an optional frontend.
- Server entrypoint: `agent_server/start_server.py` — loads `.env`, imports `agent_server.agent` to register handlers, creates `AgentServer("ResponsesAgent")`, exposes `app` (FastAPI) for workers.
- Deploy to Databricks Apps: `databricks bundle deploy` (bundle config in `databricks.yml` / `app.yaml`). `databricks bundle run <bundle>` starts the app.

3) End-to-end request flow (detailed)
1. Client sends a Responses-style POST (e.g., `/invocations`) to AgentServer.
2. MLflow `AgentServer` routes to either the `@invoke()` handler (`invoke_handler`) or `@stream()` handler (`stream_handler`) in `agent_server/agent.py`.
3. Handler extracts session id for MLflow trace (`get_session_id` in `agent_server/utils.py`) and updates trace metadata.
4. Handler tries to create a user-scoped `WorkspaceClient` (OBO) using `get_user_workspace_client()` which reads `x-forwarded-access-token` from request headers — enabling hosted tools to run as the requesting user.
5. MCP servers (hosted tools) are initialized via `init_mcp_server()` and health-checked with `connect_healthy_mcp_servers()`; unavailable servers are dropped to avoid crashing requests.
6. `create_agent()` constructs an `Agent` using `instructions=SYSTEM_PROMPT`, `model="databricks-gpt-5-2"`, `tools=[get_current_time]`, and `mcp_servers` as available.
7. The Agents SDK `Runner.run()` (non-streaming) or `Runner.run_streamed()` (streaming) executes the agent. The SDK orchestrates model calls and tool calls.
8. Model calls go through the configured OpenAI client (`AsyncDatabricksOpenAI`) and are autologged by MLflow (`mlflow.openai.autolog()`).
9. Results or stream events are converted to MLflow Responses-compatible objects and returned to the client.

4) File-by-file responsibilities and exact pointers
- `agent_server/agent.py` (core):
  - Sets default OpenAI client and API: `set_default_openai_client(AsyncDatabricksOpenAI())`, `set_default_openai_api("chat_completions")` and enables MLflow autologging.
  - Example function tool: `@function_tool def get_current_time()`.
  - MCP initialization: `init_mcp_server()` and `connect_healthy_mcp_servers()`.
  - `create_agent()` sets `instructions=SYSTEM_PROMPT` and `model="databricks-gpt-5-2"`.
  - `@invoke()` handler: `invoke_handler(request)` — constructs agent, runs `Runner.run(agent, messages)`, returns `ResponsesAgentResponse`.
  - `@stream()` handler: `stream_handler(request)` — uses `Runner.run_streamed` and yields `ResponsesAgentStreamEvent`s after processing.

- `agent_server/eda_prompts.py` (prompts):
  - `SYSTEM_PROMPT` — core system instructions for the EDA assistant (sampling, cost-safety, desired output format).
  - `SAMPLE_USER_PROMPTS` — useful user prompt templates for UI or tests (basic_summary, correlation_target, missingness_profile).

- `agent_server/utils.py` (helpers):
  - `get_session_id(request)` — session extraction for tracing.
  - `get_databricks_host()` and `build_mcp_url()` — build MCP server URLs.
  - `get_user_workspace_client()` — builds a `WorkspaceClient` from forwarded user token (`x-forwarded-access-token`).
  - `process_agent_stream_events()` — shapes streaming events and normalizes item IDs.

- `agent_server/start_server.py` (server):
  - Loads `.env` and imports `agent_server.agent` to register handlers.
  - Creates `AgentServer("ResponsesAgent")` and exposes `app` for FastAPI workers.

- `agent_server/evaluate_agent.py` (evaluation):
  - Uses `ConversationSimulator` and `mlflow.genai.evaluate()` with built-in scorers.
  - Retrieves the registered `@invoke()` function with `get_invoke_function()`.

- `scripts/start_app.py` (local run orchestration):
  - Starts backend & frontend, monitors readiness, clones frontend UI if necessary.

- `databricks.yml`, `app.yaml`, `manifest.yaml` (deployment):
  - Bundle config, env variables, linked MLflow experiment, and deploy targets.

- `pyproject.toml` (project metadata):
  - Dependencies and scripts: `quickstart`, `start-app`, `start-server`, `agent-evaluate`, `discover-tools`, `preflight`.

5) Where the LLM is configured and invoked
- Client selection & binding: `agent_server/agent.py` sets the default client with `set_default_openai_client(AsyncDatabricksOpenAI())` and `set_default_openai_api("chat_completions")`.
- Model chosen per Agent: `create_agent()` sets `model="databricks-gpt-5-2"`.
- Calls executed by the Agents SDK Runner: `Runner.run()` / `Runner.run_streamed()` (in `agent_server/agent.py`).
- MLflow autologging captures model calls and results: `mlflow.openai.autolog()` in `agent_server/agent.py`.

6) Where prompts live
- System prompt: `agent_server/eda_prompts.py:` `SYSTEM_PROMPT` (primary behavior + constraints).
- User prompt templates: `SAMPLE_USER_PROMPTS` in the same file — used by UI or tests.

7) Tools and MCP servers
- Local function tools: decorate python callables with `@function_tool` and include them in `Agent(... tools=[...])` (example: `get_current_time`).
- Hosted tools: create an `McpServer` instance that points at a Databricks MCP path (see `init_mcp_server()` in `agent_server/agent.py` which uses `build_mcp_url()` from `utils.py`).
- OBO authentication (run tools as the end user): `get_user_workspace_client()` reads the forwarded token header and constructs a `WorkspaceClient(token=token, auth_type="pat")` so MCP server calls execute on-behalf-of the user.

8) Evaluation and tracing
- Evaluation: `agent_server/evaluate_agent.py` uses `ConversationSimulator` and `mlflow.genai.evaluate()` with multiple scorers (Completeness, ToolCallCorrectness, Safety, etc.). It finds your `@invoke()` function via `get_invoke_function()` and wraps it into a `predict_fn`.
- Tracing: MLflow autologging for OpenAI calls (`mlflow.openai.autolog()`) and MLflow tracing for agent runs (`mlflow.update_current_trace()` in handlers).

9) Deployment notes and environment
- All databricks CLI commands used for deployment should pass the profile from `.env` (see AGENTS.md quickstart instructions). The `databricks.yml` defines the app and resources; `app.yaml` is used for manual app deployment.

10) Quick edit recipes
- Change model: edit `agent_server/agent.py` `create_agent()` and set `model` to a different Databricks model or an app name (`"apps/<app-name>"`).
- Edit system prompt: edit `agent_server/eda_prompts.py` `SYSTEM_PROMPT`.
- Add a function tool: define a function with `@function_tool` and add it to `Agent(... tools=[...])` in `create_agent()`.
- Add a hosted tool: add resource in Databricks, add MCP server init in `agent_server/agent.py` (like `init_mcp_server()`), and add required permissions to `databricks.yml`.

11) Example curl requests
Non-streaming request:
```bash
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{ "input": [{ "role": "user", "content": "Explore table my_db.my_table" }] }'
```

Streaming request:
```bash
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{ "input": [{ "role": "user", "content": "hi" }], "stream": true }'
```

12) Suggested next steps (I can implement for you)
- Add an in-repo diagram (SVG/PNG) that maps the sequence diagram to files.
- Add an inline file header docstring to `agent_server/agent.py` describing the lifecycle and edit points (I can create a patch).
- Add one sample prompt and a ready-to-run curl example in `README.md` or create a `docs/` folder.

If you want this documentation copied to another filename, or want any of the suggested follow-ups automated (diagram, inline code comments, or README edits), tell me which and I will apply the patch and validate it.

