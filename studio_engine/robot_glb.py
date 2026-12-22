"""Build one GLB node per rigid link from Menagerie's Panda geometry.

Each node has the link frame as its origin and no parent transform. The scene
uses metres in the same native Z-up coordinate system as the HDF5 recording.
Apache 2.0 assets from Google DeepMind MuJoCo Menagerie, see panda/LICENSE.
"""

import json
from collections import defaultdict
from pathlib import Path
from struct import pack

import mujoco as mj
import numpy as np

from .scene import LINKS


def export_robot_glb(path):
    m = mj.MjModel.from_xml_path(str(Path(__file__).parent / "panda/panda.xml"))
    document = {
        "asset": {
            "version": "2.0",
            "copyright": "Panda assets adapted from Google DeepMind MuJoCo Menagerie under Apache-2.0, see panda/LICENSE",
        },
        "scene": 0,
        "scenes": [{"nodes": list(range(len(LINKS)))}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "buffers": [],
        "bufferViews": [],
        "accessors": [],
    }
    binary = bytearray()

    def add(values, component, kind, vertex=False):
        data = np.ascontiguousarray(values)
        while len(binary) % 4:
            binary.append(0)
        i = len(document["bufferViews"])
        document["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": len(binary),
                "byteLength": data.nbytes,
                "target": 34962 if vertex else 34963,
            }
        )
        metadata = {"bufferView": i, "componentType": component, "count": len(data), "type": kind}
        if vertex:
            metadata.update(min=data.min(0).tolist(), max=data.max(0).tolist())
        document["accessors"].append(metadata)
        binary.extend(data.tobytes())
        return i

    for i in range(m.nmat):
        name = m.material(i).name
        rgb = np.asarray(m.mat_rgba[i, :3], dtype=float)
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        if name == "black":
            linear *= 0.62
        document["materials"].append(
            {
                "name": name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [*linear.tolist(), 1],
                    "metallicFactor": 0.11,
                    "roughnessFactor": 0.4,
                },
            }
        )
    for i, name in enumerate(LINKS):
        node = {"name": name, "mesh": i}
        document["nodes"].append(node)
        chunks = defaultdict(list)
        for g in np.where((m.geom_bodyid == m.body(name).id) & (m.geom_group == 2))[0]:
            mesh = m.geom_dataid[g]
            if mesh < 0:
                continue
            f0 = m.mesh_faceadr[mesh]
            faces = slice(f0, f0 + m.mesh_facenum[mesh])
            xyz = m.mesh_vert[m.mesh_vertadr[mesh] + m.mesh_face[faces].reshape(-1)]
            normals = m.mesh_normal[m.mesh_normaladr[mesh] + m.mesh_facenormal[faces].reshape(-1)]
            R = np.empty(9)
            mj.mju_quat2Mat(R, m.geom_quat[g])
            pos = xyz @ R.reshape(3, 3).T + m.geom_pos[g]
            normals = normals @ R.reshape(3, 3).T
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
            chunks[int(m.geom_matid[g])].append(np.hstack((pos, normals)))
        primitives = []
        for mat, group in chunks.items():
            data = np.concatenate(group).round(7).astype("<f4")
            unique, indices = np.unique(data, axis=0, return_inverse=True)
            index_type = 5123 if len(unique) <= 65535 else 5125
            indices = indices.astype("<u2" if index_type == 5123 else "<u4").reshape(-1)
            primitives.append(
                {
                    "attributes": {
                        "POSITION": add(unique[:, :3], 5126, "VEC3", True),
                        "NORMAL": add(unique[:, 3:], 5126, "VEC3", True),
                    },
                    "indices": add(indices, index_type, "SCALAR"),
                    "material": mat,
                }
            )
        document["meshes"].append({"name": name + "_geometries", "primitives": primitives})
    while len(binary) % 4:
        binary.append(0)
    document["buffers"].append({"byteLength": len(binary)})
    header = json.dumps(document, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    total = 12 + 8 + len(header) + 8 + len(binary)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(pack("<4sII", b"glTF", 2, total))
        out.write(pack("<I4s", len(header), b"JSON"))
        out.write(header)
        out.write(pack("<I4s", len(binary), b"BIN\0"))
        out.write(binary)
    return path
