"""The robot's geometry for the browser, read from the compiled MuJoCo model."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np


def export_scene(model: Any) -> bytes:
    """Every visual mesh as one binary: u32 header length, JSON header, then f32 and u32 arrays.

    The vertices are in body coordinates, so the client only needs one pose per body and tick.
    """
    import json

    import mujoco

    meshes, blobs, offset = [], [], 0
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_group[g] > 2:
            continue
        m = int(model.geom_dataid[g])
        va, vn = int(model.mesh_vertadr[m]), int(model.mesh_vertnum[m])
        fa, fn = int(model.mesh_faceadr[m]), int(model.mesh_facenum[m])
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        v = model.mesh_vert[va : va + vn] @ rot.reshape(3, 3).T + model.geom_pos[g]
        f = model.mesh_face[fa : fa + fn]
        mat = int(model.geom_matid[g])
        rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[g]
        vb, fb = v.astype("<f4").tobytes(), f.astype("<u4").tobytes()
        meshes.append(
            {
                "body": int(model.geom_bodyid[g]),
                "rgba": [round(float(c), 4) for c in rgba],
                "vertices": [offset, vn * 3],
                "faces": [offset + len(vb), fn * 3],
            }
        )
        blobs += [vb, fb]
        offset += len(vb) + len(fb)
    head = json.dumps({"bodies": int(model.nbody), "meshes": meshes}).encode()
    head += b" " * (-len(head) % 4)
    return struct.pack("<I", len(head)) + head + b"".join(blobs)
