"""
Tests for the fork-local MCP server computation layer (mcp_server/acoustics.py).

The computation layer imports only numpy/scipy/pyroomacoustics, so these tests
run without the ``mcp`` SDK installed (e.g. inside the wheel-building CI). The
single server-level test is skipped when ``mcp`` is unavailable. If the
``mcp_server`` directory is not present at the repository root (unusual test
layouts), the whole module is skipped rather than failing.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from mcp_server import acoustics
except Exception:  # pragma: no cover - only hit in unusual CI layouts
    pytest.skip(
        "mcp_server package not importable in this environment",
        allow_module_level=True,
    )


def test_list_materials():
    mats = acoustics.list_materials()
    assert len(mats) >= 50
    assert "hard_surface" in mats
    entry = mats["hard_surface"]
    assert set(entry) == {"description", "center_freqs_hz", "absorption_coeffs"}
    assert all(0.0 < c <= 1.0 for c in entry["absorption_coeffs"])
    assert len(entry["center_freqs_hz"]) == len(entry["absorption_coeffs"])
    # The special "anechoic" entry has no center_freqs in the database; it
    # must still come through with a well-formed (empty) frequency list.
    assert mats["anechoic"]["absorption_coeffs"] == [1.0]
    assert mats["anechoic"]["center_freqs_hz"] == []


def test_rt60_concrete_studio():
    # User story 1: 5 x 4 x 3 m room, hard (concrete-like) walls.
    res = acoustics.calculate_rt60([5.0, 4.0, 3.0], "hard_surface")
    assert res["volume_m3"] == pytest.approx(60.0, rel=1e-3)
    assert res["wall_surface_m2"] == pytest.approx(94.0, rel=1e-3)
    # Mid-band (500-1000 Hz) Sabine with alpha ~0.03 gives roughly
    # 0.161 * 60 / (94 * 0.03) ~ 3.4 s.
    assert 2.5 < res["rt60_sabine_s"] < 5.0
    assert res["rt60_eyring_s"] < res["rt60_sabine_s"]
    # hard_surface is frequency dependent, so a per-band table must exist.
    assert res["per_band"] is not None
    for row in res["per_band"]:
        assert row["rt60_sabine_s"] > 0
        assert row["rt60_eyring_s"] > 0


def test_rt60_per_wall_and_flat():
    walls = {
        "west": 0.3,
        "east": 0.3,
        "south": "brickwork",
        "north": 0.3,
        "floor": "carpet_cotton",
        "ceiling": 0.5,
    }
    res = acoustics.calculate_rt60([5.0, 4.0, 3.0], walls)
    assert res["rt60_sabine_s"] > 0

    with pytest.raises(ValueError, match="Missing wall name"):
        acoustics.calculate_rt60([5.0, 4.0, 3.0], {"west": 0.3})

    # Flat absorption for all walls: no per-band table.
    flat = acoustics.calculate_rt60([5.0, 4.0, 3.0], 0.25)
    assert flat["per_band"] is None


def test_rt60_bad_material_suggests_close_name():
    with pytest.raises(ValueError, match="hard_surface"):
        acoustics.calculate_rt60([5.0, 4.0, 3.0], "hard_surfce")


def test_ir_shoebox_wav(tmp_path):
    out = tmp_path / "rir.wav"
    res = acoustics.simulate_impulse_response(
        source=[2.0, 2.0, 1.5],
        mic_center=[4.0, 2.0, 1.5],
        output_path=str(out),
        room_dim=[6.0, 4.0, 3.0],
        materials="brickwork",
        array_type="circular",
        num_mics=4,
        radius=0.1,
        fs=16000,
        max_order=10,
    )
    saved = Path(res["saved_to"])
    assert saved.exists()
    fs_read, data = wavfile.read(saved)
    assert fs_read == 16000
    assert data.ndim == 2 and data.shape[1] == 4
    assert data.shape[0] == res["num_samples"]
    assert np.all(np.isfinite(data))
    assert np.max(np.abs(data)) > 0
    assert res["duration_s"] > 0
    assert res["format"] == "wav"


def test_ir_single_mic_npy(tmp_path):
    out = tmp_path / "rir.npy"
    res = acoustics.simulate_impulse_response(
        source=[2.0, 2.0, 1.5],
        mic_center=[4.0, 2.0, 1.5],
        output_path=str(out),
        room_dim=[6.0, 4.0, 3.0],
        materials=0.3,
        array_type="single",
        fs=16000,
        max_order=6,
    )
    arr = np.load(res["saved_to"])
    assert arr.shape == (1, res["num_samples"])
    assert arr.dtype == np.float32
    assert np.max(np.abs(arr)) > 0


def test_ir_lshaped_room(tmp_path):
    # User story 2: L-shaped room with a circular array.
    out = tmp_path / "lroom.wav"
    res = acoustics.simulate_impulse_response(
        source=[1.0, 1.0, 1.5],
        mic_center=[1.5, 5.5, 1.2],
        output_path=str(out),
        floor_corners=[[0, 0], [6, 0], [6, 4], [3, 4], [3, 7], [0, 7]],
        height=3.0,
        materials="brickwork",
        floor_material="carpet_cotton",
        array_type="circular",
        num_mics=3,
        radius=0.2,
        fs=8000,
        max_order=3,
    )
    fs_read, data = wavfile.read(res["saved_to"])
    assert fs_read == 8000
    assert data.shape[1] == 3
    assert np.max(np.abs(data)) > 0

    # A point in the notch of the L (outside the floor polygon) must be
    # rejected even though it is inside the bounding box.
    with pytest.raises(ValueError, match="outside"):
        acoustics.simulate_impulse_response(
            source=[5.0, 6.0, 1.5],
            mic_center=[1.5, 5.5, 1.2],
            output_path=str(out),
            floor_corners=[[0, 0], [6, 0], [6, 4], [3, 4], [3, 7], [0, 7]],
            height=3.0,
            materials="brickwork",
            fs=8000,
            max_order=1,
        )


def test_ir_geometry_and_bounds_errors(tmp_path):
    out = str(tmp_path / "x.wav")
    common = dict(source=[1, 1, 1], mic_center=[2, 2, 1], output_path=out)

    with pytest.raises(ValueError, match="exactly one room geometry"):
        acoustics.simulate_impulse_response(**common, materials=0.3)
    with pytest.raises(ValueError, match="exactly one room geometry"):
        acoustics.simulate_impulse_response(
            **common,
            room_dim=[5, 4, 3],
            floor_corners=[[0, 0], [5, 0], [5, 4]],
            height=3,
            materials=0.3,
        )
    with pytest.raises(ValueError, match="source"):
        acoustics.simulate_impulse_response(
            source=[7.0, 2.0, 1.5],
            mic_center=[2, 2, 1],
            output_path=out,
            room_dim=[6, 4, 3],
            materials=0.3,
        )
    with pytest.raises(ValueError, match="microphone"):
        acoustics.simulate_impulse_response(
            source=[2, 2, 1],
            mic_center=[5.95, 2.0, 1.5],
            output_path=out,
            room_dim=[6, 4, 3],
            materials=0.3,
            array_type="circular",
            num_mics=4,
            radius=0.2,
        )
    with pytest.raises(ValueError, match=r"\.wav or \.npy"):
        acoustics.simulate_impulse_response(
            source=[2, 2, 1],
            mic_center=[3, 2, 1],
            output_path=str(tmp_path / "rir.flac"),
            room_dim=[6, 4, 3],
            materials=0.3,
        )


def test_coverage_free_field_inverse_square():
    # One omni element, direct sound only: relative SPL must follow
    # -20 log10(d / d0) (spherical spreading).
    res = acoustics.simulate_array_coverage(
        room_dim=[40.0, 20.0, 12.0],
        array_center=[2.0, 10.0, 4.0],
        listener_start=[4.0, 10.0, 4.0],
        listener_end=[22.0, 10.0, 4.0],
        num_elements=1,
        element_pattern="omni",
        num_positions=4,
        materials=0.9,
        max_order=0,
        air_absorption=False,
    )
    rows = res["coverage"]
    dists = np.array([r["distance_from_array_m"] for r in rows])
    direct = np.array([r["direct_spl_db"] for r in rows])
    expected = -20.0 * np.log10(dists / dists[0])
    assert np.allclose(direct, expected, atol=0.75)
    assert np.all(np.diff(direct) < 0)
    # With max_order=0 the two columns are identical.
    total = np.array([r["total_spl_db"] for r in rows])
    assert np.allclose(direct, total)


def test_coverage_array_run_shape_and_reference():
    res = acoustics.simulate_array_coverage(
        room_dim=[20.0, 12.0, 8.0],
        array_center=[1.5, 6.0, 3.0],
        listener_start=[3.0, 6.0, 1.5],
        listener_end=[18.0, 6.0, 1.5],
        num_elements=4,
        element_spacing_m=0.35,
        aim_downtilt_deg=5.0,
        element_pattern="cardioid",
        num_positions=6,
        materials="hard_surface",
        fs=8000,
        max_order=2,
    )
    rows = res["coverage"]
    assert len(rows) == 6
    assert rows[0]["direct_spl_db"] == 0.0
    assert rows[0]["total_spl_db"] == 0.0
    for row in rows:
        assert np.isfinite(row["direct_spl_db"])
        assert np.isfinite(row["total_spl_db"])
    assert res["array"]["num_elements"] == 4
    assert res["array"]["top_z_m"] > res["array"]["bottom_z_m"]


def test_coverage_validation_errors():
    # Hang taller than the room.
    with pytest.raises(ValueError, match="array element"):
        acoustics.simulate_array_coverage(
            room_dim=[10.0, 10.0, 5.0],
            array_center=[5.0, 5.0, 4.5],
            listener_start=[2.0, 5.0, 1.5],
            listener_end=[9.0, 5.0, 1.5],
            num_elements=8,
            element_spacing_m=0.35,
        )
    # Degenerate listener line.
    with pytest.raises(ValueError, match="at least 0.1 m apart"):
        acoustics.simulate_array_coverage(
            room_dim=[10.0, 10.0, 5.0],
            array_center=[5.0, 5.0, 2.0],
            listener_start=[2.0, 5.0, 1.5],
            listener_end=[2.0, 5.0, 1.5],
        )
    # Unknown pattern.
    with pytest.raises(ValueError, match="element_pattern"):
        acoustics.simulate_array_coverage(
            room_dim=[10.0, 10.0, 5.0],
            array_center=[5.0, 5.0, 2.0],
            listener_start=[2.0, 5.0, 1.5],
            listener_end=[8.0, 5.0, 1.5],
            element_pattern="laser",
        )


def test_coverage_splay_zero_matches_legacy():
    # A zero-tilt chain with uniform heights must reproduce the legacy
    # straight vertical hang exactly (same element set, same energies).
    kwargs = dict(
        room_dim=[20.0, 12.0, 8.0],
        array_center=[1.5, 6.0, 3.0],
        listener_start=[3.0, 6.0, 1.5],
        listener_end=[18.0, 6.0, 1.5],
        num_elements=4,
        element_pattern="cardioid",
        aim_downtilt_deg=0.0,
        num_positions=5,
        materials=0.4,
        fs=8000,
        max_order=1,
        air_absorption=False,
    )
    legacy = acoustics.simulate_array_coverage(element_spacing_m=0.35, **kwargs)
    chain = acoustics.simulate_array_coverage(
        element_downtilts_deg=[0.0, 0.0, 0.0, 0.0],
        element_heights_m=[0.35] * 4,
        **kwargs,
    )
    for a, b in zip(legacy["coverage"], chain["coverage"]):
        assert b["direct_spl_db"] == pytest.approx(a["direct_spl_db"], abs=0.02)
        assert b["total_spl_db"] == pytest.approx(a["total_spl_db"], abs=0.02)
    # Chained-path metadata: top box first, same extremes as the legacy hang.
    pos = chain["array"]["element_positions_m"]
    assert len(pos) == 4
    assert pos[0][2] > pos[-1][2]
    assert chain["array"]["top_z_m"] == pytest.approx(
        legacy["array"]["top_z_m"], abs=1e-3
    )
    assert chain["array"]["bottom_z_m"] == pytest.approx(
        legacy["array"]["bottom_z_m"], abs=1e-3
    )
    assert chain["array"]["element_downtilts_deg"] == [0.0, 0.0, 0.0, 0.0]


def test_coverage_splay_tilt_reduces_back_level():
    # Uniform mechanical tilt aims both the patterns AND the line geometry
    # downward, taking energy away from the back row.
    base = dict(
        room_dim=[30.0, 15.0, 9.0],
        array_center=[1.5, 7.5, 5.0],
        listener_start=[3.0, 7.5, 1.2],
        listener_end=[28.0, 7.5, 1.2],
        num_elements=4,
        element_heights_m=[0.5] * 4,
        element_pattern="cardioid",
        num_positions=6,
        materials=0.9,
        fs=8000,
        max_order=0,
        air_absorption=False,
    )
    flat = acoustics.simulate_array_coverage(element_downtilts_deg=[0.0] * 4, **base)
    steep = acoustics.simulate_array_coverage(element_downtilts_deg=[45.0] * 4, **base)
    # A strong mechanical tilt must steepen the decay toward the back row.
    assert (
        steep["coverage"][-1]["direct_spl_db"]
        < flat["coverage"][-1]["direct_spl_db"] - 1.0
    )
    # And the chained geometry must actually lean the hang: the top box moves
    # upstage (-x) of the bottom box when tilting forward/down.
    top, bottom = (
        steep["array"]["element_positions_m"][0],
        steep["array"]["element_positions_m"][-1],
    )
    assert top[0] < bottom[0]


def test_coverage_splay_mixed_heights_span():
    # The 2151D-over-2082S case: a taller box above shorter ones.
    heights = [0.93, 0.514, 0.514, 0.514, 0.514]
    res = acoustics.simulate_array_coverage(
        room_dim=[20.0, 12.0, 8.0],
        array_center=[1.5, 6.0, 4.0],
        listener_start=[3.0, 6.0, 1.2],
        listener_end=[18.0, 6.0, 1.2],
        num_elements=5,
        element_downtilts_deg=[0.0] * 5,
        element_heights_m=heights,
        element_pattern="omni",
        num_positions=3,
        materials=0.9,
        fs=8000,
        max_order=0,
        air_absorption=False,
    )
    span = res["array"]["top_z_m"] - res["array"]["bottom_z_m"]
    expected = sum(heights) - (heights[0] + heights[-1]) / 2.0
    assert span == pytest.approx(expected, abs=1e-3)
    assert res["array"]["element_heights_m"] == pytest.approx(heights)


def test_coverage_splay_validation_errors():
    base = dict(
        room_dim=[10.0, 10.0, 5.0],
        array_center=[5.0, 5.0, 2.5],
        listener_start=[2.0, 5.0, 1.5],
        listener_end=[8.0, 5.0, 1.5],
        num_elements=3,
    )
    # Wrong list length.
    with pytest.raises(ValueError, match="element_downtilts_deg"):
        acoustics.simulate_array_coverage(element_downtilts_deg=[0.0, 5.0], **base)
    # Non-positive height.
    with pytest.raises(ValueError, match="element_heights_m"):
        acoustics.simulate_array_coverage(element_heights_m=[0.5, 0.0, 0.5], **base)
    # Tilt out of range.
    with pytest.raises(ValueError, match="element_downtilts_deg"):
        acoustics.simulate_array_coverage(
            element_downtilts_deg=[0.0, 95.0, 0.0], **base
        )
    # Chain taller than the room.
    with pytest.raises(ValueError, match="array element"):
        acoustics.simulate_array_coverage(element_heights_m=[1.8, 1.8, 1.8], **base)


def test_server_exposes_exactly_four_tools():
    pytest.importorskip("mcp")
    import asyncio

    from mcp_server import server

    tools = asyncio.run(server.mcp.list_tools())
    assert {t.name for t in tools} == {
        "list_materials",
        "calculate_rt60",
        "simulate_impulse_response",
        "simulate_array_coverage",
    }
