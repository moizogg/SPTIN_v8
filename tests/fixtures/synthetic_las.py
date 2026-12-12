"""Deterministic synthetic LAS/LAZ fixture generators across PDRF 0-7."""

from __future__ import annotations

from pathlib import Path
import struct

import laspy
from laspy.vlrs.known import WaveformPacketStruct, WaveformPacketVlr, WktCoordinateSystemVlr
from laspy.vlrs.vlrlist import VLRList
import numpy as np


def write_synthetic_las(
    path: str | Path,
    *,
    pdrf: int = 2,
    n_points: int = 64,
    include_class12: bool = True,
    include_extra_dim: bool = True,
    include_crs_vlr: bool = True,
    include_waveform_vlrs: bool = True,
    scramble_header_bbox: bool = False,
    zero_returns: bool = False,
    seed: int = 42,
) -> Path:
    """Write a deterministic synthetic LAS file covering requested PDRF and edge cases."""
    rng = np.random.default_rng(seed)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if pdrf in (0, 1, 2, 3):
        version = "1.2"
    elif pdrf in (4, 5):
        version = "1.3"
    else:
        version = "1.4"

    header = laspy.LasHeader(point_format=pdrf, version=version)
    header.scales = np.array([0.00025, 0.00025, 0.0001], dtype=np.float64)
    header.offsets = np.array([500000.0, 4500000.0, 100.0], dtype=np.float64)
    header.system_identifier = "SYNTHETIC_SENSOR"
    header.generating_software = "SPTinVisualizer_Fixture"

    if include_crs_vlr:
        wkt = 'LOCAL_CS["Synthetic Metric",UNIT["metre",1]]'
        header.vlrs.append(WktCoordinateSystemVlr(wkt))

    if pdrf in (4, 5, 9, 10) and include_waveform_vlrs:
        wf_vlr = WaveformPacketVlr(record_id=100, description="Synthetic waveform descriptor")
        wf_vlr.parsed_record = WaveformPacketStruct(
            bits_per_sample=16,
            waveform_compression_type=0,
            number_of_samples=32,
            temporal_sample_spacing=1000,
            digitizer_gain=1.0,
            digitizer_offset=0.0,
        )
        header.vlrs.append(wf_vlr)
        if version == "1.4":
            header.evlrs = VLRList(
                [
                    laspy.VLR(
                        user_id="LASF_Spec",
                        record_id=65535,
                        description="Synthetic Waveform Data Packets",
                        record_data=b"\x11\x22\x33\x44" * 32,
                    )
                ]
            )

    las = laspy.LasData(header)
    las.points = laspy.ScaleAwarePointRecord.zeros(n_points, header=header)

    las.X = rng.integers(0, 400000, size=n_points, dtype=np.int32)
    las.Y = rng.integers(0, 400000, size=n_points, dtype=np.int32)
    las.Z = rng.integers(0, 200000, size=n_points, dtype=np.int32)
    las.intensity = rng.integers(100, 65000, size=n_points, dtype=np.uint16)
    las.point_source_id = rng.integers(1, 20, size=n_points, dtype=np.uint16)
    las.user_data = rng.integers(0, 255, size=n_points, dtype=np.uint8)

    if zero_returns:
        las.return_number = np.zeros(n_points, dtype=np.uint8)
        las.number_of_returns = np.zeros(n_points, dtype=np.uint8)
    else:
        num_ret = rng.integers(1, 6, size=n_points, dtype=np.uint8)
        ret_num = rng.integers(1, num_ret + 1, dtype=np.uint8)
        las.number_of_returns = num_ret
        las.return_number = ret_num

    las.scan_direction_flag = (np.arange(n_points) % 2).astype(bool)
    las.edge_of_flight_line = ((np.arange(n_points) % 5) == 0).astype(bool)
    las.synthetic = ((np.arange(n_points) % 7) == 0).astype(bool)
    las.key_point = ((np.arange(n_points) % 11) == 0).astype(bool)
    las.withheld = ((np.arange(n_points) % 13) == 0).astype(bool)

    cls = np.zeros(n_points, dtype=np.uint8)
    cls[::4] = 2
    cls[1::4] = 6
    if include_class12 and pdrf <= 5 and n_points >= 8:
        cls[2::8] = 12  # Legacy Overlap points
    las.classification = cls

    if pdrf <= 5:
        las.scan_angle_rank = rng.integers(-90, 91, size=n_points, dtype=np.int8)
    else:
        las.scan_angle = rng.integers(-15000, 15001, size=n_points, dtype=np.int16)
        las.overlap = ((np.arange(n_points) % 8) == 2).astype(bool)
        las.scanner_channel = np.zeros(n_points, dtype=np.uint8)

    dims = set(las.point_format.dimension_names)
    if "gps_time" in dims:
        las.gps_time = 100000.0 + np.arange(n_points, dtype=np.float64) * 0.001
    if {"red", "green", "blue"}.issubset(dims):
        las.red = rng.integers(0, 65536, size=n_points, dtype=np.uint16)
        las.green = rng.integers(0, 65536, size=n_points, dtype=np.uint16)
        las.blue = rng.integers(0, 65536, size=n_points, dtype=np.uint16)
    if "wavepacket_index" in dims:
        las.wavepacket_index = np.ones(n_points, dtype=np.uint8)
        las.wavepacket_offset = np.arange(n_points, dtype=np.uint64) * 64
        las.wavepacket_size = np.full(n_points, 64, dtype=np.uint32)
        las.return_point_wave_location = np.full(n_points, 12.5, dtype=np.float32)
        las.x_t = np.full(n_points, 0.01, dtype=np.float32)
        las.y_t = np.full(n_points, -0.02, dtype=np.float32)
        las.z_t = np.full(n_points, -0.99, dtype=np.float32)

    if include_extra_dim:
        las.add_extra_dims(
            [laspy.ExtraBytesParams(name="src_custom_id", type=np.int32, description="Source custom ID")]
        )
        las.src_custom_id = np.arange(1000, 1000 + n_points, dtype=np.int32)

    las.update_header()
    las.write(out_path)

    if scramble_header_bbox:
        # Simulate UE4 plugin bug writing (MaxX, MaxY, MaxZ, MinX, MinY, MinZ) at offset 179
        raw = bytearray(out_path.read_bytes())
        max_x, min_x, max_y, min_y, max_z, min_z = struct.unpack_from("<6d", raw, 179)
        struct.pack_into("<6d", raw, 179, max_x, max_y, max_z, min_x, min_y, min_z)
        out_path.write_bytes(bytes(raw))

    return out_path
