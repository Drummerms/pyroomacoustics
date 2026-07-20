"""
Computation layer for the pyroomacoustics MCP server.

This module holds all acoustics computations and input validation used by the
MCP server in ``server.py``. It deliberately imports only numpy, scipy, and
pyroomacoustics (never the ``mcp`` SDK) so that it stays importable and
testable in environments where the MCP package is not installed, such as the
wheel-building CI.

Conventions: distances in meters, angles in degrees, sampling frequencies in
Hz, times in seconds. All functions raise ``ValueError`` with an actionable
message on invalid input; the MCP layer forwards those messages verbatim to
the calling AI client.
"""

import difflib
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import pyroomacoustics as pra
from pyroomacoustics.acoustics import rt60_sabine
from pyroomacoustics.directivities import (
    Cardioid,
    DirectionVector,
    FigureEight,
    HyperCardioid,
    SubCardioid,
)
from pyroomacoustics.parameters import materials_absorption_table

# Points must be at least this far (meters) from any wall of a shoebox room.
WALL_MARGIN = 0.01

# Guard against log10(0) for zero-energy responses (e.g. directivity nulls).
_EPS = 1e-30

# Caps that keep a single tool call at interactive latency.
MAX_MICS = 100
MAX_ARRAY_ELEMENTS = 24
FS_MIN, FS_MAX = 8000, 48000
MAX_ORDER_SHOEBOX = 40
MAX_ORDER_POLYGON = 6
MAX_ORDER_COVERAGE = 12

# The exact wall names pra.ShoeBox expects in a per-wall materials dict.
WALL_KEYS = ("west", "east", "south", "north", "floor", "ceiling")

# First-order element patterns available for the coverage tool ("omni" maps to
# no directivity object at all, which pyroomacoustics treats as omnidirectional).
ELEMENT_PATTERNS = ("omni", "subcardioid", "cardioid", "hypercardioid", "figure_eight")
_PATTERN_CLASSES = {
    "subcardioid": SubCardioid,
    "cardioid": Cardioid,
    "hypercardioid": HyperCardioid,
    "figure_eight": FigureEight,
}


def _material_from_spec(spec, what="material"):
    """Coerce a material name or flat absorption coefficient into a Material.

    Parameters
    ----------
    spec: str or float
        A material name from the pyroomacoustics database, or a flat energy
        absorption coefficient in (0, 1].
    what: str
        Label used in error messages.

    Returns
    -------
    pyroomacoustics.parameters.Material
    """
    if isinstance(spec, bool):
        raise ValueError(
            f"{what} must be a material name or an absorption coefficient, "
            "not a boolean."
        )
    if isinstance(spec, str):
        if spec not in materials_absorption_table:
            close = difflib.get_close_matches(
                spec, materials_absorption_table.keys(), n=3, cutoff=0.4
            )
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise ValueError(
                f"Unknown {what} name '{spec}'.{hint} Call the list_materials "
                f"tool for all {len(materials_absorption_table)} valid names."
            )
        return pra.Material(spec)
    if isinstance(spec, (int, float, np.integer, np.floating)):
        a = float(spec)
        if not 0.0 < a <= 1.0:
            raise ValueError(
                f"Flat absorption coefficient for {what} must be in (0, 1], got {a}."
            )
        return pra.Material(a)
    raise ValueError(
        f"{what} must be a material name (string) or a flat absorption "
        f"coefficient (number), got {type(spec).__name__}."
    )


def _shoebox_materials(materials):
    """Coerce a user material spec into what ``pra.ShoeBox`` accepts.

    Accepts a single name/coefficient (applied to all walls) or a dict with
    exactly the six wall keys ``west, east, south, north, floor, ceiling``.
    """
    if materials is None:
        raise ValueError(
            "materials is required: a material name, a flat absorption "
            "coefficient in (0, 1], or a per-wall dict with the keys "
            f"{list(WALL_KEYS)}."
        )
    if isinstance(materials, dict):
        unknown = sorted(set(materials) - set(WALL_KEYS))
        if unknown:
            raise ValueError(
                f"Unknown wall name(s) {unknown}; valid wall names are "
                f"{list(WALL_KEYS)}."
            )
        missing = sorted(set(WALL_KEYS) - set(materials))
        if missing:
            raise ValueError(
                f"Missing wall name(s) {missing}: a per-wall dict must cover "
                "all six walls, or pass a single material for all walls."
            )
        return {
            name: _material_from_spec(spec, what=f"material for wall '{name}'")
            for name, spec in materials.items()
        }
    return _material_from_spec(materials)


def _as_point(p, name):
    """Validate and return a 3D point as a float ndarray of shape (3,)."""
    try:
        arr = np.asarray(p, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a list of 3 numbers [x, y, z] in meters.")
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(
            f"{name} must be a list of 3 finite numbers [x, y, z] in meters, "
            f"got {p!r}."
        )
    return arr


def _check_room_dim(room_dim):
    dim = _as_point(room_dim, "room_dim")
    if np.any(dim <= 2 * WALL_MARGIN):
        raise ValueError(f"room_dim values must be positive (meters), got {list(dim)}.")
    return dim


def _check_inside_shoebox(points, room_dim, what):
    """Require every point to be inside the box with a small wall margin."""
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    bad = np.any(pts < WALL_MARGIN, axis=1) | np.any(
        pts > room_dim - WALL_MARGIN, axis=1
    )
    if np.any(bad):
        i = int(np.argmax(bad))
        raise ValueError(
            f"{what} at {[round(float(v), 3) for v in pts[i]]} m is outside "
            f"the room or closer than {WALL_MARGIN} m to a wall; the room "
            f"spans [0, 0, 0] to {[float(v) for v in room_dim]} m."
        )


def _check_int_range(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    v = int(value)
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}, got {v}.")
    return v


def _check_fs(fs):
    if isinstance(fs, bool) or not isinstance(
        fs, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"fs must be a number in Hz, got {fs!r}.")
    v = int(round(float(fs)))
    if not FS_MIN <= v <= FS_MAX:
        raise ValueError(f"fs must be between {FS_MIN} and {FS_MAX} Hz, got {fs}.")
    return v


def _rt60_eyring(S, V, a, m, c):
    """Eyring RT60 with the air absorption term applied with the textbook sign.

    ``pyroomacoustics.acoustics.rt60_eyring`` computes
    ``-(24 ln10 / c) V / (S ln(1 - a) + 4 m V)``, i.e. the ``4 m V`` air term
    is added next to the negative ``S ln(1 - a)`` term, which makes air
    absorption LENGTHEN the predicted RT60 (and can flip its sign for large
    ``m V``). The textbook Eyring formula subtracts wall and air absorption
    together: ``RT60 = (24 ln10 / c) V / (-S ln(1 - a) + 4 m V)``, which this
    helper implements. For ``m = 0`` both are identical.
    """
    return (24 * np.log(10) / c) * V / (-S * np.log(1 - a) + 4 * m * V)


def list_materials():
    """List every material in the pyroomacoustics absorption database.

    Returns
    -------
    dict
        Mapping of material name to ``description``, ``center_freqs_hz`` and
        ``absorption_coeffs`` (energy absorption per octave band, 0-1).
    """
    return {
        name: {
            "description": entry.get("description", ""),
            "center_freqs_hz": [float(f) for f in entry.get("center_freqs", [])],
            "absorption_coeffs": [float(cf) for cf in entry["coeffs"]],
        }
        for name, entry in sorted(materials_absorption_table.items())
    }


def calculate_rt60(room_dim, materials, include_air_absorption=False):
    """Theoretical RT60 (Sabine and Eyring) of a rectangular room.

    Parameters
    ----------
    room_dim: list of 3 floats
        Interior dimensions [x, y, z] in meters.
    materials: str, float, or dict
        Material name, flat absorption coefficient in (0, 1], or per-wall dict
        with keys ``west, east, south, north, floor, ceiling``.
    include_air_absorption: bool
        Include air absorption (matters for large rooms and high bands).

    Returns
    -------
    dict
        Mid-band (500-1000 Hz) Sabine/Eyring RT60 in seconds — the
        conventional single-number RT60 — plus a per-octave-band table when
        the materials are frequency dependent, room volume and surface area.
    """
    dim = _check_room_dim(room_dim)
    mats = _shoebox_materials(materials)
    # fs only sets the octave-band grid onto which multi-band materials are
    # resampled; it has no other effect on the theoretical formulas.
    room = pra.ShoeBox(
        dim, fs=16000, materials=mats, air_absorption=bool(include_air_absorption)
    )

    V = float(room.volume)
    c = float(room.c)
    areas = np.array([w.area() for w in room.walls])
    S = float(np.sum(areas))
    # (n_walls, n_bands) energy absorption, already resampled by the room.
    absorption = np.array([w.absorption for w in room.walls])
    n_bands = absorption.shape[1]
    air = (
        np.zeros(n_bands)
        if room.air_absorption is None
        else np.asarray(room.air_absorption, dtype=float)
    )

    # Per band: equivalent absorption over the total surface, then the
    # formulas exactly as documented by the pyroomacoustics helpers
    # (a = sum(a_w S_w) / S). Unlike Room.rt60_theory, which harmonic-means
    # the helpers per wall (counting the 4mV air term once per wall), this
    # counts air absorption once.
    sab = np.empty(n_bands)
    eyr = np.empty(n_bands)
    for i in range(n_bands):
        a_eq = min(float(np.sum(absorption[:, i] * areas) / S), 0.9999)
        m = float(air[i]) if i < len(air) else float(air[-1])
        sab[i] = rt60_sabine(S, V, a_eq, m, c)
        eyr[i] = _rt60_eyring(S, V, a_eq, m, c)

    if room.is_multi_band:
        centers = np.asarray(room.octave_bands.centers, dtype=float)
        per_band = [
            {
                "center_freq_hz": round(float(centers[i]), 1),
                "rt60_sabine_s": round(float(sab[i]), 3),
                "rt60_eyring_s": round(float(eyr[i]), 3),
            }
            for i in range(n_bands)
        ]
        # Headline value: mid-band RT60 (mean of the bands nearest 500 Hz and
        # 1 kHz) — the conventional single-number RT60 acousticians quote. A
        # bandwidth-weighted average would skew toward high frequencies, where
        # octave bands are widest and most materials absorb the most.
        mid = sorted({int(np.argmin(np.abs(centers - f))) for f in (500.0, 1000.0)})
        sabine = float(np.mean(sab[mid]))
        eyring = float(np.mean(eyr[mid]))
        definition = "mid-band (500-1000 Hz) value; see per_band for the full curve"
    else:
        per_band = None
        sabine = float(sab[0])
        eyring = float(eyr[0])
        definition = "single value (frequency-flat materials)"

    return {
        "room_dim_m": [float(v) for v in dim],
        "volume_m3": round(V, 2),
        "wall_surface_m2": round(S, 2),
        "air_absorption_included": bool(include_air_absorption),
        "rt60_sabine_s": round(sabine, 3),
        "rt60_eyring_s": round(eyring, 3),
        "rt60_definition": definition,
        "per_band": per_band,
        "notes": (
            "Theoretical values from room geometry and material absorption. "
            "Sabine suits live rooms (low average absorption); Eyring is more "
            "accurate as absorption grows."
        ),
    }


def _build_mic_array(center, array_type, num_mics, radius, spacing, direction):
    """Return microphone positions as an (M, 3) array."""
    if array_type not in ("single", "circular", "linear"):
        raise ValueError(
            f"array_type must be 'single', 'circular' or 'linear', got "
            f"'{array_type}'."
        )
    if array_type == "single":
        return center[None, :]
    n = _check_int_range(num_mics, "num_mics", 1, MAX_MICS)
    if array_type == "circular":
        if not (np.isscalar(radius) and np.isfinite(radius) and radius > 0):
            raise ValueError(f"radius must be a positive number, got {radius!r}.")
        ang = 2.0 * np.pi * np.arange(n) / n
        offsets = np.stack(
            [radius * np.cos(ang), radius * np.sin(ang), np.zeros(n)], axis=1
        )
        return center[None, :] + offsets
    # linear
    if not (np.isscalar(spacing) and np.isfinite(spacing) and spacing > 0):
        raise ValueError(f"spacing must be a positive number, got {spacing!r}.")
    d = np.asarray(direction, dtype=float)
    if d.shape != (3,) or not np.all(np.isfinite(d)) or np.linalg.norm(d) == 0:
        raise ValueError(
            f"direction must be a non-zero 3D vector [dx, dy, dz], got "
            f"{direction!r}."
        )
    u = d / np.linalg.norm(d)
    k = (np.arange(n) - (n - 1) / 2.0) * spacing
    return center[None, :] + k[:, None] * u[None, :]


def _resolve_output_path(output_path):
    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("output_path must be a non-empty file path string.")
    p = Path(output_path).expanduser()
    if p.suffix.lower() not in (".wav", ".npy"):
        raise ValueError(f"output_path must end in .wav or .npy, got '{output_path}'.")
    p = p.resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def simulate_impulse_response(
    source,
    mic_center,
    output_path,
    room_dim=None,
    floor_corners=None,
    height=None,
    materials=None,
    floor_material=None,
    ceiling_material=None,
    array_type="circular",
    num_mics=6,
    radius=0.1,
    spacing=0.05,
    direction=(1.0, 0.0, 0.0),
    fs=16000,
    max_order=None,
    ray_tracing=False,
    air_absorption=False,
):
    """Simulate a room impulse response and save it to a .wav or .npy file.

    Parameters
    ----------
    source: list of 3 floats
        Sound source position [x, y, z] in meters (omnidirectional).
    mic_center: list of 3 floats
        Center of the microphone array in meters.
    output_path: str
        Where to save the result; extension selects the format (.wav or .npy).
    room_dim: list of 3 floats, optional
        Rectangular room dimensions. Provide EITHER this OR floor_corners.
    floor_corners: list of [x, y] pairs, optional
        Floor outline of a polygonal room (e.g. L-shaped), extruded to height.
    height: float, optional
        Room height in meters; required with floor_corners.
    materials: str, float, or dict
        Wall materials. For rectangular rooms optionally a per-wall dict
        (west, east, south, north, floor, ceiling); for polygonal rooms a
        single name/coefficient for the vertical walls.
    floor_material, ceiling_material: str or float, optional
        Polygonal rooms only; default to ``materials``.
    array_type: str
        'single', 'circular' (xy-plane around mic_center) or 'linear'.
    num_mics, radius, spacing, direction:
        Array geometry parameters (see array_type).
    fs: int
        Sampling frequency in Hz (8000-48000).
    max_order: int, optional
        Image source reflection order; default 17 for rectangular rooms and 3
        for polygonal rooms (general-polyhedron images are expensive).
    ray_tracing: bool
        Add stochastic ray tracing for a full reverberant tail (slower).
    air_absorption: bool
        Simulate air absorption.

    Returns
    -------
    dict
        Absolute saved path, format, fs, channel count, duration, and a median
        measured RT60 of the simulated response when measurable.
    """
    if (room_dim is None) == (floor_corners is None):
        raise ValueError(
            "Provide exactly one room geometry: room_dim=[x, y, z] for a "
            "rectangular room, OR floor_corners=[[x, y], ...] plus height for "
            "a polygonal (e.g. L-shaped) room."
        )
    fs = _check_fs(fs)
    src = _as_point(source, "source")
    center = _as_point(mic_center, "mic_center")
    mic_pos = _build_mic_array(center, array_type, num_mics, radius, spacing, direction)
    out = _resolve_output_path(output_path)

    if room_dim is not None:
        if floor_material is not None or ceiling_material is not None:
            raise ValueError(
                "For rectangular rooms use the per-wall materials dict "
                "(keys include 'floor' and 'ceiling') instead of "
                "floor_material/ceiling_material."
            )
        dim = _check_room_dim(room_dim)
        mo = (
            17
            if max_order is None
            else _check_int_range(max_order, "max_order", 0, MAX_ORDER_SHOEBOX)
        )
        mats = _shoebox_materials(materials)
        _check_inside_shoebox(src, dim, "source")
        _check_inside_shoebox(mic_pos, dim, "microphone")
        room = pra.ShoeBox(
            dim,
            fs=fs,
            materials=mats,
            max_order=mo,
            ray_tracing=bool(ray_tracing),
            air_absorption=bool(air_absorption),
        )
    else:
        corners = np.asarray(floor_corners, dtype=float)
        if corners.ndim != 2 or corners.shape[1] != 2 or corners.shape[0] < 3:
            raise ValueError(
                "floor_corners must be a list of at least 3 [x, y] points "
                "describing the floor outline."
            )
        if height is None or not np.isfinite(height) or height <= 0:
            raise ValueError("height (meters, > 0) is required with floor_corners.")
        if isinstance(materials, dict):
            raise ValueError(
                "For polygonal rooms, materials must be a single name or "
                "coefficient for the vertical walls; use floor_material and "
                "ceiling_material for the horizontal surfaces."
            )
        if materials is None:
            raise ValueError(
                "materials is required: a material name or a flat absorption "
                "coefficient for the walls."
            )
        mo = (
            3
            if max_order is None
            else _check_int_range(max_order, "max_order", 0, MAX_ORDER_POLYGON)
        )
        room = pra.Room.from_corners(
            corners.T,
            fs=fs,
            max_order=mo,
            materials=_material_from_spec(materials, "wall material"),
            ray_tracing=bool(ray_tracing),
            air_absorption=bool(air_absorption),
        )
        fmat = _material_from_spec(
            floor_material if floor_material is not None else materials,
            "floor material",
        )
        cmat = _material_from_spec(
            ceiling_material if ceiling_material is not None else materials,
            "ceiling material",
        )
        room.extrude(float(height), materials={"floor": fmat, "ceiling": cmat})
        for label, p in [("source", src)] + [
            (f"microphone {i}", m) for i, m in enumerate(mic_pos)
        ]:
            if not room.is_inside(p, include_borders=False):
                raise ValueError(
                    f"{label} at {[round(float(v), 3) for v in p]} m is "
                    "outside the polygonal room (check floor_corners, height "
                    "and the position)."
                )

    room.add_source(src)
    room.add_microphone_array(mic_pos.T)
    room.compute_rir()

    rirs = [np.asarray(room.rir[m][0], dtype=np.float64) for m in range(len(mic_pos))]
    n_samples = max(len(h) for h in rirs)
    data = np.zeros((n_samples, len(rirs)), dtype=np.float32)
    for i, h in enumerate(rirs):
        data[: len(h), i] = h

    if out.suffix.lower() == ".wav":
        wavfile.write(out, fs, data)
    else:
        np.save(out, np.ascontiguousarray(data.T))

    rt60_measured = None
    try:
        vals = np.asarray(room.measure_rt60(decay_db=30)).ravel()
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if vals.size:
            rt60_measured = round(float(np.median(vals)), 3)
    except Exception:
        rt60_measured = None

    return {
        "saved_to": str(out),
        "format": out.suffix.lower().lstrip("."),
        "fs_hz": fs,
        "num_mics": int(len(rirs)),
        "num_samples": int(n_samples),
        "duration_s": round(n_samples / fs, 3),
        "rt60_measured_s": rt60_measured,
        "mic_positions_m": [[round(float(v), 3) for v in p] for p in mic_pos],
        "notes": (
            "Float32 impulse responses, one channel per microphone, not "
            "normalized. For .npy the array shape is (num_mics, num_samples) "
            "and fs_hz is NOT embedded in the file."
        ),
    }


def _make_directivity(pattern, aim_azimuth_deg, aim_downtilt_deg):
    """Fresh directivity object for one array element (None = omni)."""
    if pattern == "omni":
        return None
    orientation = DirectionVector(
        azimuth=float(aim_azimuth_deg),
        colatitude=90.0 + float(aim_downtilt_deg),
        degrees=True,
    )
    return _PATTERN_CLASSES[pattern](orientation)


def _check_float_list(values, name, n, lo, hi):
    """Validate a per-element list of exactly ``n`` finite numbers in [lo, hi]."""
    if not isinstance(values, (list, tuple)) or len(values) != n:
        raise ValueError(
            f"{name} must be a list of exactly num_elements={n} numbers "
            f"(top box first), got {values!r}."
        )
    out = []
    for v in values:
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float, np.integer, np.floating))
            or not np.isfinite(v)
        ):
            raise ValueError(f"{name} entries must be finite numbers, got {v!r}.")
        f = float(v)
        if not lo <= f <= hi:
            raise ValueError(f"{name} entries must be between {lo} and {hi}, got {f}.")
        out.append(f)
    return out


def _chained_elements(center, tilts_deg, heights_m, aim_azimuth_deg):
    """Element centers for a splayed (J) hang, chained top box first.

    Models the hang as rigid segments, the same abstraction array-prediction
    software uses: box ``i`` is a segment of length ``heights_m[i]`` tilted
    ``tilts_deg[i]`` degrees from vertical toward ``aim_azimuth_deg``; each
    segment starts where the previous one ends and the box center is the
    segment midpoint. The chain is finally translated so the centroid of the
    centers lands on ``center``.

    Returns
    -------
    tuple of ndarray
        ``(centers, joints)`` with shapes ``(n, 3)`` and ``(n + 1, 3)``.
    """
    az = np.radians(float(aim_azimuth_deg))
    t = np.radians(np.asarray(tilts_deg, dtype=float))
    h = np.asarray(heights_m, dtype=float)
    dirs = np.stack(
        [np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), -np.cos(t)], axis=1
    )
    steps = dirs * h[:, None]
    joints = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
    centers = joints[:-1] + steps / 2.0
    shift = center - centers.mean(axis=0)
    return centers + shift, joints + shift


def simulate_array_coverage(
    room_dim,
    array_center,
    listener_start,
    listener_end,
    num_elements=8,
    element_spacing_m=0.35,
    aim_azimuth_deg=0.0,
    aim_downtilt_deg=0.0,
    element_pattern="cardioid",
    num_positions=20,
    materials="hard_surface",
    fs=16000,
    max_order=6,
    air_absorption=True,
    element_downtilts_deg=None,
    element_heights_m=None,
):
    """SPL coverage of a loudspeaker line array along a listener line.

    Places ``num_elements`` coherently driven point sources hung around
    ``array_center``, aimed at ``aim_azimuth_deg`` (0 = +x direction), then
    evaluates the energy received at ``num_positions`` points spaced evenly
    from ``listener_start`` to ``listener_end``.

    Straight hang (default): elements are stacked vertically
    ``element_spacing_m`` apart and share ``aim_downtilt_deg``.

    Splayed (J) hang: pass ``element_downtilts_deg`` — one absolute downward
    SITE angle per box, TOP box first, exactly as array-prediction software
    reports (not incremental splay) — and optionally ``element_heights_m``
    (per-box cabinet front heights, top first). Boxes are then chained down
    the curve like a rigging calculator, so uniform angles model a
    mechanically tilted straight hang. If only one list is given, the other
    dimension falls back to ``aim_downtilt_deg`` / ``element_spacing_m``.

    Returns per-position relative SPL in dB for two conditions: direct sound
    only (reflection order 0 — the standard coverage/"throw" metric) and total
    including reflections up to ``max_order``. The 0 dB reference is the first
    listener position, per column.
    """
    dim = _check_room_dim(room_dim)
    fs = _check_fs(fs)
    mo = _check_int_range(max_order, "max_order", 0, MAX_ORDER_COVERAGE)
    n_el = _check_int_range(num_elements, "num_elements", 1, MAX_ARRAY_ELEMENTS)
    n_pos = _check_int_range(num_positions, "num_positions", 2, MAX_MICS)
    if element_pattern not in ELEMENT_PATTERNS:
        raise ValueError(
            f"element_pattern must be one of {list(ELEMENT_PATTERNS)}, got "
            f"'{element_pattern}'."
        )
    if n_el > 1 and not (
        np.isscalar(element_spacing_m)
        and np.isfinite(element_spacing_m)
        and element_spacing_m > 0
    ):
        raise ValueError(
            f"element_spacing_m must be a positive number, got "
            f"{element_spacing_m!r}."
        )
    if not -89.0 <= float(aim_downtilt_deg) <= 89.0:
        raise ValueError(
            "aim_downtilt_deg must be between -89 and 89 degrees (positive "
            "aims downward)."
        )
    # Validate the material spec early, before any simulation work.
    _shoebox_materials(materials)

    center = _as_point(array_center, "array_center")
    start = _as_point(listener_start, "listener_start")
    end = _as_point(listener_end, "listener_end")
    line = end - start
    line_len = float(np.linalg.norm(line))
    if line_len < 0.1:
        raise ValueError(
            "listener_start and listener_end must be at least 0.1 m apart."
        )

    use_chain = element_downtilts_deg is not None or element_heights_m is not None
    if use_chain:
        if element_downtilts_deg is not None:
            tilts = _check_float_list(
                element_downtilts_deg, "element_downtilts_deg", n_el, -89.0, 89.0
            )
        else:
            tilts = [float(aim_downtilt_deg)] * n_el
        if element_heights_m is not None:
            heights = _check_float_list(
                element_heights_m, "element_heights_m", n_el, 0.001, 10.0
            )
        else:
            heights = _check_float_list(
                [element_spacing_m] * n_el,
                "element_spacing_m (used as per-element height)",
                n_el,
                0.001,
                10.0,
            )
        spacing = 0.0  # geometry comes from the heights list instead
        elements, joints = _chained_elements(center, tilts, heights, aim_azimuth_deg)
        _check_inside_shoebox(
            np.vstack([elements, joints]),
            dim,
            f"array element (splayed hang of {n_el} elements centered at "
            f"{[float(v) for v in center]})",
        )
    else:
        tilts = [float(aim_downtilt_deg)] * n_el
        heights = None
        spacing = element_spacing_m if n_el > 1 else 0.0
        z_off = (np.arange(n_el) - (n_el - 1) / 2.0) * spacing
        elements = center[None, :] + np.stack(
            [np.zeros(n_el), np.zeros(n_el), z_off], axis=1
        )
        _check_inside_shoebox(
            elements,
            dim,
            f"array element (hang of {n_el} elements, {spacing} m apart,"
            f" centered at {[float(v) for v in center]})",
        )

    t = np.linspace(0.0, 1.0, n_pos)
    mics = start[None, :] + t[:, None] * line[None, :]
    _check_inside_shoebox(mics, dim, "listener position")

    def energies(order):
        room = pra.ShoeBox(
            dim,
            fs=fs,
            materials=_shoebox_materials(materials),
            max_order=order,
            air_absorption=bool(air_absorption),
        )
        for p, tilt in zip(elements, tilts):
            room.add_source(
                p.tolist(),
                directivity=_make_directivity(element_pattern, aim_azimuth_deg, tilt),
            )
        room.add_microphone_array(mics.T)
        room.compute_rir()
        e = np.empty(n_pos)
        for m_i in range(n_pos):
            # Coherent sum over elements = one signal driving the whole hang.
            rir_list = room.rir[m_i]
            acc = np.zeros(max(len(h) for h in rir_list))
            for h in rir_list:
                acc[: len(h)] += h
            e[m_i] = float(np.sum(acc * acc))
        return e

    e_total = energies(mo)
    e_direct = energies(0) if mo > 0 else e_total

    def rel_db(e):
        return 10.0 * np.log10((e + _EPS) / (e[0] + _EPS))

    direct_db = rel_db(e_direct)
    total_db = rel_db(e_total)
    dist_line = t * line_len
    dist_array = np.linalg.norm(mics - center[None, :], axis=1)

    coverage = [
        {
            "position_m": [round(float(v), 3) for v in mics[i]],
            "distance_along_line_m": round(float(dist_line[i]), 3),
            "distance_from_array_m": round(float(dist_array[i]), 3),
            "direct_spl_db": round(float(direct_db[i]), 2),
            "total_spl_db": round(float(total_db[i]), 2),
        }
        for i in range(n_pos)
    ]
    array_meta = {
        "num_elements": n_el,
        "element_pattern": element_pattern,
        "bottom_z_m": round(float(np.min(elements[:, 2])), 3),
        "top_z_m": round(float(np.max(elements[:, 2])), 3),
        "aim_azimuth_deg": float(aim_azimuth_deg),
    }
    if use_chain:
        array_meta["element_downtilts_deg"] = [round(v, 2) for v in tilts]
        array_meta["element_heights_m"] = [round(v, 3) for v in heights]
        array_meta["element_positions_m"] = [
            [round(float(v), 3) for v in p] for p in elements
        ]
    else:
        array_meta["element_spacing_m"] = float(spacing)
        array_meta["aim_downtilt_deg"] = float(aim_downtilt_deg)

    return {
        "coverage": coverage,
        "array": array_meta,
        "simulation": {
            "fs_hz": fs,
            "max_order": mo,
            "air_absorption": bool(air_absorption),
            "materials": (
                materials if not isinstance(materials, dict) else "per-wall dict"
            ),
        },
        "notes": [
            "0 dB reference = the first listener position (applied per column).",
            "direct_spl_db is line-of-sight energy only (reflection order 0) — "
            "the standard coverage/'throw' metric.",
            "total_spl_db adds reflections up to max_order, so it "
            "under-represents the late reverberant field.",
            "Elements are idealized first-order patterns driven coherently; "
            "real cabinet/waveguide HF beaming is not modeled.",
            "Levels are relative energies, not calibrated absolute SPL.",
        ],
    }
