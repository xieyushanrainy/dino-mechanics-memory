"""Material presets for Experiment A (appearance intervention).

Torch-free, pure data: each condition specifies a Principled-BSDF override
(base_color RGBA, roughness, metallic) applied uniformly to every mesh slot
in the GLB, keeping geometry, transforms, cameras, lighting, resolution,
sampled points, visibility masks and point-to-pixel coordinates unchanged
(only appearance varies), per the plan. "original" applies no override at
all (used for the reproduction check and as condition 1).
"""
from __future__ import annotations

# Order matches the plan's condition list (1..6).
CONDITIONS = {
    "original": None,
    "neutral_matte_grey": {"base_color": (0.55, 0.55, 0.55, 1.0), "roughness": 0.90, "metallic": 0.0},
    "metal": {"base_color": (0.70, 0.71, 0.74, 1.0), "roughness": 0.22, "metallic": 1.0},
    "wood": {"base_color": (0.42, 0.27, 0.14, 1.0), "roughness": 0.55, "metallic": 0.0},
    "fabric_leather": {"base_color": (0.32, 0.17, 0.12, 1.0), "roughness": 0.82, "metallic": 0.05},
    "rubber": {"base_color": (0.04, 0.04, 0.045, 1.0), "roughness": 0.95, "metallic": 0.0},
}

CONDITION_ORDER = tuple(CONDITIONS.keys())


def validate() -> None:
    for name, spec in CONDITIONS.items():
        if name == "original":
            assert spec is None, "original must not override material"
            continue
        assert set(spec.keys()) == {"base_color", "roughness", "metallic"}, name
        assert len(spec["base_color"]) == 4
        assert all(0.0 <= v <= 1.0 for v in spec["base_color"]), name
        assert 0.0 <= spec["roughness"] <= 1.0, name
        assert 0.0 <= spec["metallic"] <= 1.0, name


if __name__ == "__main__":
    validate()
    print(f"{len(CONDITIONS)} material conditions OK: {list(CONDITIONS)}")
