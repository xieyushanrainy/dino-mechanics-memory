"""Blender --python worker for Experiment A (appearance intervention).

NOT a production file: lives only in this isolated experiment package. Adapts
(does not modify) the scene/camera/lighting setup used by
DINO_VLM_sim_dataset_gen/rendering/pbr_four_views.py so retextured renders are
geometrically and photometrically comparable to the dataset's original PBR
views, then additionally computes the points_physics -> pixels_xy point
correspondence needed for point-aligned DINO feature extraction (since the
frozen v4_resimulation dataset lineage does not retain a points_and_views.npz
for these UIDs -- see README.md "Appearance intervention: correspondence
reconstruction").

Invocation (mirrors rendering/render_selected_pbr.py's host-side call):
    blender --background --factory-startup --python \
        blender_appearance_pbr_and_projection.py -- \
        --object-path <original_uid>.glb \
        --output-dir <dest> \
        --request-json <path to JSON with points_physics/point_mask/source_to_rollout> \
        --material-condition <original|neutral_matte_grey|metal|wood|fabric_leather|rubber> \
        --resolution 2048 --samples 64 --quality 95 --elevation 15.0 \
        --device GPU --background flat

Writes into --output-dir:
    views/{front,right,back,left}.webp   (identical naming/order to pbr_four_views.py)
    cameras.json                          (per-view azimuth/elevation/camera_to_world)
    correspondence.json                   (points_physics, pixels_xy, visible, view_names,
                                            point-row order identical to the input request)
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import bpy_extras
from mathutils import Matrix, Vector


VIEW_AZIMUTHS = {"front": 0.0, "right": 90.0, "back": 180.0, "left": 270.0}
VIEW_NAMES = ("front", "right", "back", "left")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--object-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--request-json", required=True)
    parser.add_argument("--material-condition", default="original")
    parser.add_argument("--donor-object-path")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--elevation", type=float, default=15.0)
    parser.add_argument("--device", choices=("GPU", "CPU"), default="GPU")
    parser.add_argument("--background", choices=("flat", "studio", "transparent"), default="flat")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:])


def reset_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for datablock in list(datablocks):
            datablocks.remove(datablock)


def mesh_objects():
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def bounds():
    points = [obj.matrix_world @ Vector(corner) for obj in mesh_objects() for corner in obj.bound_box]
    if not points:
        raise RuntimeError("The GLB contains no mesh objects")
    minimum = Vector(tuple(min(point[i] for point in points) for i in range(3)))
    maximum = Vector(tuple(max(point[i] for point in points) for i in range(3)))
    return minimum, maximum


def raw_world_vertices():
    """All vertices of every mesh object, in Blender WORLD space, evaluated
    right after import_scene.gltf (i.e. before normalize_object() rescales
    anything). Same technique render_trajectory_video.py uses for its own
    --mesh-coordinate-mode fit alignment -- see the fit_points_to_mesh_frame()
    docstring below for why this is needed instead of trusting any single
    analytical "source space" convention for source_to_rollout_matrix."""
    vertices = [
        obj.matrix_world @ vertex.co
        for obj in mesh_objects()
        for vertex in obj.data.vertices
    ]
    if not vertices:
        raise RuntimeError("The GLB contains no mesh vertices")
    return vertices


def fit_points_to_mesh_frame(points_source_raw, mesh_vertices):
    """Rescale/re-center points_source_raw (physics points inverse-transformed
    by source_to_rollout_matrix_4x4) to match the RAW, as-imported mesh's own
    Blender world-space bounding box, by fitting extents -- exactly the
    technique render_trajectory_video.py's --mesh-coordinate-mode fit already
    uses (point_extent/mesh_extent ratio), just applied in the opposite
    direction (there it maps mesh -> source/point space; here we need
    points -> raw mesh space, so the SAME normalize_object() call downstream
    can be applied uniformly to both the mesh and these points).

    This exists because "source space" (as implied by inverting
    source_to_rollout_matrix_4x4) is NOT the same coordinate frame as the raw
    GLB's own as-imported geometry: for at least one real UID, the raw mesh's
    Blender world-space bounding box (after composing its full glTF node-
    transform chain -- these Sketchfab/FBX-sourced GLBs bake arbitrary scale
    and axis-orientation into that chain) has an extent roughly two orders of
    magnitude larger than points_source_raw's own extent. Feeding
    points_source_raw directly into normalize_object()'s (center, scale) --
    which are derived from the RAW mesh's bounds -- silently collapsed every
    correspondence point down to a tiny cluster near the object's centroid,
    buried inside the mesh surface and therefore occluded from every camera
    angle: 0/2048 points visible in all 4 views, for every material
    condition including "original". Fitting bounding boxes first (this
    function) makes the points land on the mesh's actual surface before
    normalize_object() rescales both into the shared camera-friendly frame."""
    mesh_lower = Vector(tuple(min(v[i] for v in mesh_vertices) for i in range(3)))
    mesh_upper = Vector(tuple(max(v[i] for v in mesh_vertices) for i in range(3)))
    point_lower = Vector(tuple(min(p[i] for p in points_source_raw) for i in range(3)))
    point_upper = Vector(tuple(max(p[i] for p in points_source_raw) for i in range(3)))
    mesh_extent = max(max(mesh_upper[i] - mesh_lower[i] for i in range(3)), 1e-8)
    point_extent = max(max(point_upper[i] - point_lower[i] for i in range(3)), 1e-8)
    fit_scale = mesh_extent / point_extent
    mesh_center = (mesh_lower + mesh_upper) * 0.5
    point_center = (point_lower + point_upper) * 0.5
    return [
        [
            mesh_center[i] + (p[i] - point_center[i]) * fit_scale
            for i in range(3)
        ]
        for p in points_source_raw
    ], {
        "fit_scale": fit_scale, "mesh_extent": mesh_extent, "point_extent": point_extent,
        "mesh_center": list(mesh_center), "point_center": list(point_center),
    }


def normalize_object():
    """Identical to pbr_four_views.normalize_object, but also returns the
    (center, scale) actually applied so points_physics can be mapped into the
    same normalized camera-space frame the renderer uses."""
    minimum, maximum = bounds()
    size = maximum - minimum
    largest = max(size)
    if largest <= 0:
        raise RuntimeError("The GLB has a zero-sized bounding box")
    center = (minimum + maximum) * 0.5
    scale = 1.6 / largest
    roots = [obj for obj in bpy.context.scene.objects if obj.parent is None]
    root = bpy.data.objects.new("AssetRoot", None)
    bpy.context.scene.collection.objects.link(root)
    for obj in roots:
        obj.parent = root
    root.scale = (scale,) * 3
    root.location = -center * scale
    bpy.context.view_layer.update()
    new_minimum, new_maximum = bounds()
    return new_minimum, new_maximum, center, scale


def apply_material_override(condition_name: str, spec) -> None:
    if spec is None:  # "original": leave the GLB's own materials untouched.
        return
    base_color = tuple(spec["base_color"])
    roughness = float(spec["roughness"])
    metallic = float(spec["metallic"])
    material = bpy.data.materials.new(f"override_{condition_name}")
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    # Socket name differs across Blender versions ("Metallic" pre-4.x vs "Metallic" still in 4.x AgX branch).
    for key in ("Metallic",):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = metallic
    for obj in mesh_objects():
        obj.data.materials.clear()
        obj.data.materials.append(material)


def transplant_donor_materials(donor_object_path: str) -> dict:
    """Import a donor GLB, copy its material graphs, discard donor geometry,
    and assign the copied materials to the already-imported target meshes.

    Image textures and node graphs are preserved.  UV coordinates necessarily
    remain those of the target mesh: vertex/UV transfer would alter or assume a
    correspondence between unrelated geometries and is outside this causal
    appearance-only intervention.
    """
    targets = list(mesh_objects())
    target_ids = {id(obj) for obj in targets}
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(donor_object_path), merge_vertices=True)
    donors = [obj for obj in mesh_objects() if id(obj) not in target_ids]
    copied = []
    seen = set()
    for obj in donors:
        for slot in obj.material_slots:
            material = slot.material
            if material is not None and material.name not in seen:
                clone = material.copy()
                clone.name = f"donor_transplant_{material.name}"
                clone.use_fake_user = True
                if clone.use_nodes:
                    nodes = clone.node_tree.nodes
                    links = clone.node_tree.links
                    coordinates = nodes.new("ShaderNodeTexCoord")
                    coordinates.name = "DonorTransplantGeneratedCoordinates"
                    for node in nodes:
                        if node.type != "TEX_IMAGE":
                            continue
                        node.projection = "BOX"
                        node.projection_blend = 0.20
                        node.extension = "REPEAT"
                        links.new(coordinates.outputs["Generated"], node.inputs["Vector"])
                copied.append(clone)
                seen.add(material.name)
    if not copied:
        raise RuntimeError("The donor GLB contains no transferable materials")
    for obj in donors:
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.view_layer.update()
    for object_index, obj in enumerate(targets):
        slot_count = max(len(obj.data.materials), 1)
        obj.data.materials.clear()
        for slot_index in range(slot_count):
            obj.data.materials.append(copied[(object_index + slot_index) % len(copied)])
    return {
        "donor_object_path": os.path.abspath(donor_object_path),
        "donor_material_names": [material.name for material in copied],
        "mapping": "donor materials cycled over target slots; image textures use generated-coordinate box projection",
    }


def add_area_light(name, location, energy, size):
    data = bpy.data.lights.new(name=name, type="AREA")
    data.energy = energy
    data.shape = "DISK"
    data.size = size
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (-obj.location).to_track_quat("-Z", "Y").to_euler()


def setup_lighting(minimum, background_mode):
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.18, 0.18, 0.18, 1.0)
    background.inputs["Strength"].default_value = 0.8
    add_area_light("Key", (3.5, -4.0, 4.5), 850.0, 4.0)
    add_area_light("Fill", (-4.0, -1.0, 2.5), 450.0, 5.0)
    add_area_light("Rim", (1.0, 4.0, 3.5), 650.0, 3.0)
    if background_mode == "studio":
        bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, minimum.z - 0.025))
        plane = bpy.context.object
        plane.name = "StudioFloor"
        material = bpy.data.materials.new("StudioFloorMaterial")
        material.use_nodes = True
        bsdf = material.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.18, 0.18, 0.18, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.82
        plane.data.materials.append(material)


def configure_render(args):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE" if args.samples == 0 else "CYCLES"
    if args.samples > 0:
        scene.cycles.device = args.device
        scene.cycles.samples = args.samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.03
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 5
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 4
        if args.device == "GPU":
            preferences = bpy.context.preferences.addons["cycles"].preferences
            for backend in ("OPTIX", "CUDA", "METAL"):
                try:
                    preferences.compute_device_type = backend
                    preferences.get_devices()
                    for device in preferences.devices:
                        device.use = device.type != "CPU"
                    break
                except Exception:
                    continue
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "WEBP"
    scene.render.image_settings.color_mode = "RGBA" if args.background == "transparent" else "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.quality = args.quality
    scene.render.film_transparent = args.background == "transparent"
    scene.render.use_file_extension = True
    scene.view_settings.look = "AgX - Medium High Contrast"


def camera_matrix(camera):
    return [[float(value) for value in row] for row in camera.matrix_world]


def render_views(args, target):
    camera_data = bpy.data.cameras.new("Camera")
    camera_data.lens = 52
    camera_data.sensor_width = 36
    camera = bpy.data.objects.new("Camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera

    elevation = math.radians(args.elevation)
    distance = 3.2
    views = {}
    cameras_by_view = {}
    for name, azimuth_degrees in VIEW_AZIMUTHS.items():
        azimuth = math.radians(azimuth_degrees)
        camera.location = (
            distance * math.cos(elevation) * math.cos(azimuth),
            distance * math.cos(elevation) * math.sin(azimuth),
            distance * math.sin(elevation),
        )
        camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        path = Path(args.output_dir) / "views" / f"{name}.webp"
        bpy.context.scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        views[name] = {
            "azimuth_degrees": azimuth_degrees, "elevation_degrees": args.elevation,
            "camera_to_world": camera_matrix(camera), "image": str(path.name),
        }
        cameras_by_view[name] = camera.matrix_world.copy()
    return views, cameras_by_view, camera


def project_points(points_source, point_mask, cameras_by_view, camera_obj, resolution):
    """points_source: list of [x,y,z] already in the *raw source* (post-import,
    pre-normalize) mesh frame -- caller applies inverse(source_to_rollout) to
    physics points before calling this. Returns pixels_xy [N,4,2], visible
    [N,4] bool, view_names (VIEW_NAMES order)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene
    pixels_xy = [[[0.0, 0.0] for _ in VIEW_NAMES] for _ in points_source]
    visible = [[False for _ in VIEW_NAMES] for _ in points_source]
    for view_index, view_name in enumerate(VIEW_NAMES):
        matrix_world = cameras_by_view[view_name]
        camera_obj.matrix_world = matrix_world
        bpy.context.view_layer.update()
        camera_location = matrix_world.translation
        for point_index, (raw_point, valid) in enumerate(zip(points_source, point_mask)):
            if not valid:
                continue
            world_point = Vector(raw_point)
            co = bpy_extras.object_utils.world_to_camera_view(scene, camera_obj, world_point)
            in_frame = (0.0 <= co.x <= 1.0) and (0.0 <= co.y <= 1.0) and co.z > 0.0
            pixels_xy[point_index][view_index] = [co.x * resolution, (1.0 - co.y) * resolution]
            if not in_frame:
                continue
            direction = (world_point - camera_location)
            distance = direction.length
            if distance <= 1e-9:
                visible[point_index][view_index] = True
                continue
            direction.normalize()
            hit, location, _normal, _index, _obj, _matrix = scene.ray_cast(
                depsgraph, camera_location, direction,
            )
            occluded = hit and (location - camera_location).length < distance - 1e-3
            visible[point_index][view_index] = not occluded
    return pixels_xy, visible


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import appearance_materials  # noqa: E402

    args = parse_args()
    output_dir = Path(args.output_dir)
    (output_dir / "views").mkdir(parents=True, exist_ok=True)
    request = json.loads(Path(args.request_json).read_text())
    points_physics = request["points_physics"]  # frame-0 physics-space points, [N,3]
    point_mask = request["point_mask"]  # [N] bool
    source_to_rollout = request["source_to_rollout_matrix_4x4"]  # row-major 4x4

    reset_scene()
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(args.object_path), merge_vertices=True)

    inverse_transform = Matrix([source_to_rollout[i] for i in range(4)]).inverted()
    points_source_raw = []
    for point in points_physics:
        vector = inverse_transform @ Vector((point[0], point[1], point[2], 1.0))
        points_source_raw.append([vector.x / vector.w, vector.y / vector.w, vector.z / vector.w])

    # Fit points_source_raw onto the raw mesh's own bounding box BEFORE
    # normalize_object() runs -- see fit_points_to_mesh_frame() docstring.
    points_source_raw, fit_report = fit_points_to_mesh_frame(points_source_raw, raw_world_vertices())

    minimum, maximum, center, scale = normalize_object()
    points_normalized = [
        [(p[0] - center.x) * scale, (p[1] - center.y) * scale, (p[2] - center.z) * scale]
        for p in points_source_raw
    ]

    donor_report = None
    if args.donor_object_path:
        if args.material_condition != "donor_material":
            raise ValueError("--donor-object-path requires --material-condition donor_material")
        donor_report = transplant_donor_materials(args.donor_object_path)
    else:
        apply_material_override(args.material_condition, appearance_materials.CONDITIONS[args.material_condition])
    setup_lighting(minimum, args.background)
    configure_render(args)
    views, cameras_by_view, camera_obj = render_views(args, (minimum + maximum) * 0.5)
    pixels_xy, visible = project_points(points_normalized, point_mask, cameras_by_view, camera_obj, args.resolution)

    metadata = {
        "object_path": os.path.abspath(args.object_path),
        "material_condition": args.material_condition,
        "renderer": bpy.app.version_string,
        "engine": bpy.context.scene.render.engine,
        "resolution": args.resolution, "samples": args.samples,
        "image_format": "WEBP", "background": args.background, "views": views,
        "donor_material_transplant": donor_report,
    }
    (output_dir / "cameras.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    correspondence = {
        "points_physics": points_physics, "pixels_xy": pixels_xy, "visible": visible,
        "view_names": list(VIEW_NAMES), "point_row_order": "identical to points_physics input",
        "normalization": {"center": [center.x, center.y, center.z], "scale": scale},
        "point_to_mesh_frame_fit": fit_report,
    }
    (output_dir / "correspondence.json").write_text(json.dumps(correspondence))
    (output_dir / "COMPLETE").touch()


if __name__ == "__main__":
    main()
