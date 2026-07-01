# Blender LangGraph Agent

> **Text-to-3D with Blender and a local LLM** — describe a scene in plain English, watch a deterministic LangGraph agent plan the geometry, execute it through Blender MCP, and export `.blend`, `.glb`, and `.png` results.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama-green.svg)](https://ollama.com)
[![Blender](https://img.shields.io/badge/3D-Blender-orange.svg)](https://www.blender.org)
[![License](https://img.shields.io/badge/license-Educational-lightgrey.svg)](LICENSE)

---

## What is this?

This repo turns **natural language prompts** into **structured 3D scenes** inside Blender.

Built for 3D artists, technical artists, and AI tinkerers who want a **local, deterministic** alternative to black-box generative tools. Every run is inspectable: the agent parses intent, plans the scene, generates the tool actions, executes them in Blender (or mock mode), validates the result, and exports everything.

## Why 3D people care

- **Prompt-to-Scene**: "Create a low-poly car with four wheels and glowing headlights" → geometry + materials + lights + camera.
- **No API keys**: runs on local Ollama models (free, private, offline).
- **Blender-native**: outputs `.blend`, `.glb`, and rendered `.png` previews, ready for the viewport or the web.
- **Transparent pipeline**: inspect each step (intent, scene plan, actions, validation) in the Streamlit UI instead of trusting a black box.
- **Mock-mode friendly**: develop and test prompts without even opening Blender.

## Architecture

```
User prompt
    ↓
Intent Parser  →  structured task, objects, constraints
    ↓
Scene Planner  →  Z-up / XY-ground Blender plan
    ↓
Tool Planner   →  executable Blender MCP actions
    ↓
Blender MCP Executor  →  real Blender or mock execution
    ↓
Scene Validator  →  checks against the original intent
    ↓
Scene Exporter  →  .blend, .glb, .png
    ↓
Final Response Composer
```

## Try it in 60 seconds

```bash
# 1. Install uv (fast Python package manager)
pip install uv

# 2. Clone and enter the repo
git clone <repository-url>
cd 3d_thing

# 3. Install dependencies
uv sync

# 4. Configure environment
cp .env.example .env

# 5. Run the web UI
uv run streamlit run app.py
```

Open `http://localhost:8501` and type a prompt like:

> *Create a low-poly car with four wheels and glowing headlights.*

### Before first run

1. **Install Ollama**: [ollama.com](https://ollama.com)
2. **Pull a model**:
   ```bash
   ollama pull qwen2.5-coder:3b
   ```
3. **Start the server**:
   ```bash
   ollama serve
   ```

Mock mode is on by default, so you can test without a Blender connection.

## Real Blender execution

To drive a live Blender instance instead of simulating actions:

1. Set `BLENDER_MCP_MOCK=false` in `.env`.
2. Start Blender with the MCP server enabled.
3. Restart the Streamlit app.

```env
BLENDER_MCP_MOCK=false
BLENDER_MCP_HOST=localhost
BLENDER_MCP_PORT=9876
```

The agent will execute actions directly in the active Blender scene and frame the result with camera and lights.

## Exported outputs

Each run writes a timestamped folder:

```
outputs/
└── run_YYYYMMDD_HHMMSS/
    ├── scene.blend      # Native Blender project
    ├── scene.glb        # Web-ready GLB
    ├── preview.png      # Rendered preview
    └── result.json      # Full run trace
```

In mock mode, `result.json` is still produced so you can inspect the planned pipeline.

## Sample prompts

Copy-paste these into the UI to get started:

- *Create a low-poly car with four wheels and glowing headlights.*
- *Create a small bedroom with a bed, desk, window, and lamp.*
- *Create a solar system scene with orbit paths.*
- *Create a robot made of simple primitives.*
- *Create a rotating product display stand with a camera and lights.*

## Model recommendations

Set your model in `.env`:

```env
OLLAMA_MODEL=qwen2.5-coder:3b
```

| Model | Best for |
|---|---|
| `qwen2.5-coder:3b` | Default — fast, good at structured JSON |
| `qwen2.5-coder:7b-instruct` | Higher quality, slower |
| `llama3.2:3b` | Very fast, lightweight |
| `mistral:7b` | Strong general reasoning |

## Project structure

```
.
├── app.py                          # Streamlit UI
├── pyproject.toml                  # uv project config
├── .env.example
├── src/
│   ├── config.py                   # Settings (model, mock mode, etc.)
│   ├── graph.py                    # LangGraph graph
│   ├── state.py                    # Agent state schema
│   ├── llm.py                      # Ollama integration
│   ├── prompts.py                  # Node prompts
│   ├── blender_mcp_client.py       # Blender MCP client + mock
│   ├── nodes/                      # Graph nodes
│   │   ├── intent_parser.py
│   │   ├── scene_planner.py
│   │   ├── tool_action_planner.py
│   │   ├── blender_executor.py
│   │   ├── scene_validator.py
│   │   ├── scene_exporter.py
│   │   └── final_response.py
│   └── utils/                      # JSON + file helpers
├── outputs/                        # Generated at runtime
└── examples/
    └── sample_prompts.md
```

## Development commands

```bash
# Run the UI
uv run streamlit run app.py

# Run tests
uv run pytest

# Run linting
uv run ruff check .
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Ollama not connecting | Make sure `ollama serve` is running and `OLLAMA_BASE_URL` in `.env` is correct. |
| Model not found | Run `ollama pull qwen2.5-coder:3b`. |
| JSON errors from the LLM | Switch to `qwen2.5-coder` or a larger model. |
| Streamlit fails to start | Run `uv sync` and check Python is 3.10+. |
| Want real Blender | Set `BLENDER_MCP_MOCK=false` and connect a Blender MCP server. |

## License

This project is provided as-is for educational and prototyping purposes.

## Contributing

Contributions are welcome. Open an issue or pull request if you want to extend the tool set, improve prompts, or add support for other MCP servers.
