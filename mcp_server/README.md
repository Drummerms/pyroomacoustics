# pyroomacoustics MCP server

A headless [Model Context Protocol](https://modelcontextprotocol.io) (MCP)
server that lets an AI client (Claude Code, Claude Desktop, or any MCP host)
run room-acoustics simulations with
[pyroomacoustics](https://github.com/LCAV/pyroomacoustics). It communicates
over stdio and exposes four tools:

| Tool | What it does |
|------|--------------|
| `list_materials` | Lists all 91 wall materials (name, description, per-band absorption) usable by the other tools. |
| `calculate_rt60` | Theoretical RT60 (Sabine + Eyring, broadband and per octave band) of a rectangular room from its dimensions and wall materials. |
| `simulate_impulse_response` | Simulates a room impulse response (rectangular or polygonal/L-shaped room, single/circular/linear mic array) and saves it as `.wav` or `.npy`. |
| `simulate_array_coverage` | Models a vertical loudspeaker line array in a hall and returns direct + total SPL vs. distance along a listener line — for checking coverage/"throw". |

Units everywhere: meters, degrees, Hz, seconds. Rooms are axis-aligned with
one corner at `[0, 0, 0]`.

## Setup

### From this repository (recommended here)

The repo's `.venv` already has pyroomacoustics installed (editable, with the
compiled extensions). Just add the MCP SDK if it isn't present:

```sh
uv pip install mcp        # or: .venv/bin/pip install mcp
```

### Standalone

The server is not packaged; you need this repository (or at least the
`mcp_server/` directory) on disk and a Python environment with the
dependencies:

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r mcp_server/requirements.txt
```

Then point your MCP host at `.../mcp_server/server.py` as shown below.
Requires Python ≥ 3.10 (the `mcp` package's minimum).

## Running / registering the server

The server is stdio-based — the MCP host launches it; you don't run it in a
terminal (running it by hand just waits on stdin).

**Claude Code:**

```sh
claude mcp add pyroomacoustics -- \
  /ABSOLUTE/PATH/TO/pyroomacoustics/.venv/bin/python \
  /ABSOLUTE/PATH/TO/pyroomacoustics/mcp_server/server.py
```

**Claude Desktop** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "pyroomacoustics": {
      "command": "/ABSOLUTE/PATH/TO/pyroomacoustics/.venv/bin/python",
      "args": ["/ABSOLUTE/PATH/TO/pyroomacoustics/mcp_server/server.py"]
    }
  }
}
```

## Example asks (one per tool user story)

- *Studio designer:* "What's the RT60 of a 5 m × 4 m × 3 m room with bare
  concrete walls, per octave band?" → `calculate_rt60` with
  `materials="unpainted_concrete"` (the AI can call `list_materials` first).
- *Researcher:* "Simulate the impulse response of an L-shaped room with a
  6-mic circular array and save it as a wav." → `simulate_impulse_response`
  with `floor_corners=[[0,0],[6,0],[6,4],[3,4],[3,7],[0,7]]`, `height=3`,
  `array_type="circular"`, `output_path="~/rirs/lroom.wav"`.
- *Live-sound engineer:* "Will an 8-box hang at the stage cover the back row
  of a 30 m deep hall within 6 dB?" → `simulate_array_coverage` with the hall
  dimensions, `array_center` at the hang, and a listener line from the front
  row to the back row at ear height (~1.2 m seated); read where
  `direct_spl_db` crosses −6 dB.

## Physics notes and limitations

- **Direct vs. total SPL (coverage tool):** `direct_spl_db` is line-of-sight
  energy only — the standard metric for coverage/throw decisions.
  `total_spl_db` adds reflections up to `max_order` (default 6), so it shows
  the room's contribution but under-represents the late reverberant field.
  Both are referenced to the first listener position; nothing is calibrated
  absolute SPL.
- **Line-array behavior is emergent:** the elements are driven coherently, so
  near-field cylindrical spreading (< 6 dB per distance doubling) and comb
  effects arise from the physics of the stacked sources themselves.
- **Splayed (J) arrays:** pass `element_downtilts_deg` — one absolute site
  angle per box, top box first, exactly what prediction software (EVA
  PREVIEW, ArrayCalc, Soundvision) reports — and optionally
  `element_heights_m` for per-box cabinet heights (e.g. a sub above shorter
  full-range boxes). Boxes are chained down the curve like a rigging
  calculator; identical angles model a mechanically tilted straight hang.
- **Element patterns are idealized** first-order families (cardioid etc.).
  Real cabinet/waveguide HF beaming and per-element gain/delay shading are
  not modeled; treat results as coverage sanity checks, not ArrayCalc/
  Soundvision replacements.
- **RT60 is theoretical** (Sabine/Eyring from geometry + material tables) —
  fine for treatment planning, no substitute for measurement. Sabine
  overestimates in dead rooms; Eyring is better as absorption grows.
- **Impulse responses are unnormalized float32** research data. Some media
  players won't play float wavs; numpy/scipy/librosa read them fine.
- Still excluded: per-element delay/gain shading, 2D seat grids, measured
  (SOFA) loudspeaker directivities.

## Tests

From the repository root:

```sh
MPLBACKEND=Agg .venv/bin/python -m pytest tests/test_mcp_server.py -v
```

The computation layer (`acoustics.py`) is testable without the `mcp` package;
one server-level test is skipped automatically when `mcp` isn't installed.
