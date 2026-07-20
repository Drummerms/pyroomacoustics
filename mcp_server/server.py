"""
MCP server exposing pyroomacoustics room-acoustics tools over stdio.

Run directly:      python mcp_server/server.py
Or as a module:    python -m mcp_server.server   (from the repo root)

The tool docstrings below are deliberately written as prose for the AI client
(FastMCP sends them verbatim as the tool descriptions; the parameter schema is
generated from the type annotations). All computation and validation lives in
``acoustics.py``.
"""

import sys
from pathlib import Path
from typing import Literal, Optional, Union

from mcp.server.fastmcp import FastMCP

try:
    from mcp_server import acoustics
except ImportError:  # direct script execution: put the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mcp_server import acoustics

MaterialSpec = Union[str, float, dict[str, Union[str, float]]]

mcp = FastMCP(
    "pyroomacoustics",
    instructions=(
        "Room-acoustics simulation tools backed by the pyroomacoustics "
        "library: theoretical reverberation time (RT60), room impulse "
        "response (RIR) simulation saved to .wav/.npy, and loudspeaker "
        "line-array SPL coverage along a listener line. Units are meters, "
        "degrees, Hz and seconds; rooms have one corner at [0, 0, 0]. When "
        "choosing wall materials, call list_materials first to get valid "
        "names."
    ),
)


@mcp.tool()
def list_materials() -> dict:
    """List every wall material available to the other tools.

    Returns a mapping from material name to its description, octave-band
    center frequencies in Hz, and energy absorption coefficients (0-1, higher
    = more absorptive). Use these exact names in the materials arguments of
    calculate_rt60, simulate_impulse_response and simulate_array_coverage.
    """
    return acoustics.list_materials()


@mcp.tool()
def calculate_rt60(
    room_dim: list[float],
    materials: MaterialSpec,
    include_air_absorption: bool = False,
) -> dict:
    """Calculate the theoretical reverberation time (RT60) of a rectangular room.

    room_dim is the interior size [x, y, z] in meters. materials is a material
    name from list_materials, a flat energy absorption coefficient in (0, 1],
    or a dict assigning one of those to each wall with the exact keys west,
    east, south, north, floor, ceiling. Returns Sabine and Eyring RT60 in
    seconds (the conventional mid-band 500-1000 Hz value when materials are
    frequency dependent) plus a per-octave-band table, room volume and wall
    surface area. Set include_air_absorption=true for large rooms.
    """
    return acoustics.calculate_rt60(room_dim, materials, include_air_absorption)


@mcp.tool()
def simulate_impulse_response(
    source: list[float],
    mic_center: list[float],
    output_path: str,
    room_dim: Optional[list[float]] = None,
    floor_corners: Optional[list[list[float]]] = None,
    height: Optional[float] = None,
    materials: Optional[MaterialSpec] = None,
    floor_material: Union[str, float, None] = None,
    ceiling_material: Union[str, float, None] = None,
    array_type: Literal["single", "circular", "linear"] = "circular",
    num_mics: int = 6,
    radius: float = 0.1,
    spacing: float = 0.05,
    direction: Optional[list[float]] = None,
    fs: int = 16000,
    max_order: Optional[int] = None,
    ray_tracing: bool = False,
    air_absorption: bool = False,
) -> dict:
    """Simulate a room impulse response (RIR) and save it to a local file.

    Room geometry: pass EITHER room_dim=[x, y, z] for a rectangular room OR
    floor_corners=[[x, y], ...] plus height for a polygonal room such as an
    L-shape (the floor outline is extruded upward). materials is required: a
    material name, a flat absorption coefficient in (0, 1], or (rectangular
    rooms only) a per-wall dict with keys west, east, south, north, floor,
    ceiling; polygonal rooms take one wall material plus optional
    floor_material / ceiling_material.

    The omnidirectional source sits at source=[x, y, z]. The microphone array
    is centered at mic_center: array_type 'single' (one mic), 'circular'
    (num_mics on a circle of the given radius in the horizontal plane), or
    'linear' (num_mics along the unit vector direction, spacing meters apart).

    The impulse response is computed with the image source method (max_order
    reflections; default 17 rectangular / 3 polygonal). Set ray_tracing=true
    for a full reverberant tail (slower), air_absorption=true for realism in
    larger rooms. Saved as float32 with one channel per mic: .wav embeds fs,
    .npy stores an array of shape (num_mics, num_samples). Returns the
    absolute saved path, duration, and a measured RT60 of the simulated
    response when measurable.
    """
    return acoustics.simulate_impulse_response(
        source=source,
        mic_center=mic_center,
        output_path=output_path,
        room_dim=room_dim,
        floor_corners=floor_corners,
        height=height,
        materials=materials,
        floor_material=floor_material,
        ceiling_material=ceiling_material,
        array_type=array_type,
        num_mics=num_mics,
        radius=radius,
        spacing=spacing,
        direction=direction if direction is not None else [1.0, 0.0, 0.0],
        fs=fs,
        max_order=max_order,
        ray_tracing=ray_tracing,
        air_absorption=air_absorption,
    )


@mcp.tool()
def simulate_array_coverage(
    room_dim: list[float],
    array_center: list[float],
    listener_start: list[float],
    listener_end: list[float],
    num_elements: int = 8,
    element_spacing_m: float = 0.35,
    aim_azimuth_deg: float = 0.0,
    aim_downtilt_deg: float = 0.0,
    element_pattern: Literal[
        "omni", "subcardioid", "cardioid", "hypercardioid", "figure_eight"
    ] = "cardioid",
    num_positions: int = 20,
    materials: MaterialSpec = "hard_surface",
    fs: int = 16000,
    max_order: int = 6,
    air_absorption: bool = True,
    element_downtilts_deg: Optional[list[float]] = None,
    element_heights_m: Optional[list[float]] = None,
) -> dict:
    """Estimate SPL coverage ("throw") of a loudspeaker line array in a room.

    Models a hang of num_elements coherently driven loudspeakers around
    array_center inside a rectangular room room_dim=[x, y, z]. By default the
    hang is a straight vertical stack, element_spacing_m apart, with one
    first-order directivity pattern aimed at aim_azimuth_deg (0 = toward +x)
    and aim_downtilt_deg of downward tilt. The listener line runs from
    listener_start to listener_end (e.g. front row to back row at ear height)
    with num_positions evaluation points.

    For a splayed (J) array, pass element_downtilts_deg: one absolute downward
    SITE angle per box, TOP box first — exactly what prediction software (e.g.
    EVA PREVIEW, ArrayCalc) reports; do NOT pass incremental box-to-box splay.
    Optionally add element_heights_m (per-box cabinet front heights, top
    first, e.g. a taller sub above shorter full-range boxes). Boxes are
    chained down the curve like a rigging calculator, so identical angles in
    the list model a mechanically tilted straight hang. If only one list is
    given, the other dimension falls back to element_spacing_m /
    aim_downtilt_deg.

    Returns, per position: the distance along the line and from the array, and
    two relative SPL values in dB referenced to the FIRST listener position —
    direct_spl_db (line-of-sight only; the standard coverage metric: find
    where it drops below your target, e.g. -6 dB) and total_spl_db (including
    reflections up to max_order, showing how much the room fills in). Levels
    are relative, not calibrated absolute SPL.
    """
    return acoustics.simulate_array_coverage(
        room_dim=room_dim,
        array_center=array_center,
        listener_start=listener_start,
        listener_end=listener_end,
        num_elements=num_elements,
        element_spacing_m=element_spacing_m,
        aim_azimuth_deg=aim_azimuth_deg,
        aim_downtilt_deg=aim_downtilt_deg,
        element_pattern=element_pattern,
        num_positions=num_positions,
        materials=materials,
        fs=fs,
        max_order=max_order,
        air_absorption=air_absorption,
        element_downtilts_deg=element_downtilts_deg,
        element_heights_m=element_heights_m,
    )


if __name__ == "__main__":
    mcp.run()
