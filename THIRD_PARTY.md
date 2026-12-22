# Third-party components and data

The [project license](LICENSE) applies to original code. Preserve the notices accompanying the following components.

| Component | Location and terms |
|---|---|
| Franka Panda | [Upstream derivation and runtime modifications](studio_engine/NOTICES.md) and [Apache 2.0](studio_engine/panda/LICENSE). The [GLB](web/panda.glb) derives from the included visual meshes. |
| SO-101 | [Source and modifications](robots_lab/README.md#model-license) and [Apache 2.0](robots_lab/so101/LICENSE). The command-conditioned model includes its [geometry notice](benchmark/pilots/robot_v2/GEOMETRY-LICENSE.txt). |
| MemoBench | [Reference metrics and notice](benchmark/MemoBench-LICENSE.md). The [dataset](https://huggingface.co/datasets/tonyc54/MemoBench) provides camera poses and return annotations. The repository includes numerical measurements, manifests and phase metadata. Download the videos under the provider’s terms. |
| Studio | [Three.js](licenses/three.txt), [Lucide](licenses/lucide.txt), [Inter](licenses/inter.txt) and [JetBrains Mono](licenses/jetbrains-mono.txt). Pinned packages are listed in [the npm lockfile](websrc/package-lock.json). |
| Browser runtime | [Engine and mesh notices](wasm/NOTICE.md), [fflate](licenses/fflate.txt) and [gifenc](licenses/gifenc.txt) |
| Export | [LeRobot adapter and dependencies](lerobot_agent/THIRD_PARTY.md) |
| Additional datasets | [SO-101](benchmark/pilots/robot_v2/README.md), [EMG-1](benchmark/pilots/emg_v2/README.md) and [phone RGB-D](benchmark/pilots/phone/README.md) each have a separate acquisition path. No real test footage is included. |

The project has no affiliation with the dataset providers. The local results use the specified subsets and preprocessing. External comparison figures are reported values and do not imply a matched evaluation.
