#!/bin/bash
# Render one rollout's three arms to mesh video, for the resting-pose comparison.
#
# The NPZs come from `export_best_pipeline.py`; this maps them back onto the
# object's own textured GLB through the dataset generator's Blender renderer. The
# metadata.json the exporter writes beside them is what draws the floor -- without
# it an impossible resting pose has nothing to look impossible against.
#
#   usage: render_best_pipeline.sh <uid> <zero-padded rollout> <export root>
#   e.g.   render_best_pipeline.sh e582d1be... 06 /tmp/renders
#
# Rendered media is deliberately NOT committed: this repo gitignores /video/ and
# tracks no mp4s. Re-run this to regenerate it.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
RENDERER=${DMM_RENDERER:-/Users/yushanxie/workspace/cgvi/term3/coderepos/DINO_VLM_sim_dataset_gen/render_trajectory_video.py}
BLENDER=${DMM_BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
GLB_ROOT=${DMM_GLB_ROOT:-$ROOT/new_datasets/backupsoft/v4_resimulation_bundle_150/objects}

UID_=$1; ROLLOUT=$2; OUTROOT=$3
GLB=$GLB_ROOT/$UID_/asset.glb
DIR=$OUTROOT/$UID_/rollout_$ROLLOUT
CACHE=$OUTROOT/.render_cache

for REQUIRED in "$RENDERER" "$GLB" "$DIR/metadata.json"; do
  [ -e "$REQUIRED" ] || { echo "missing: $REQUIRED"; exit 1; }
done

for ARM in baseline best ground_truth; do
  [ -f "$DIR/$ARM.npz" ] || { echo "  no $ARM.npz, skipping"; continue; }
  [ -f "$DIR/render_$ARM/rollout_00_mesh.mp4" ] && { echo "  have $ARM"; continue; }
  echo "  rendering $UID_ rollout $ROLLOUT :: $ARM"
  python "$RENDERER" \
    --trajectory-file "$DIR/$ARM.npz" --metadata-file "$DIR/metadata.json" \
    --mesh-file "$GLB" --mesh-coordinate-mode fit --mode mesh --uid "$UID_" \
    --rollout-index 0 --resolution 512 --camera-view three_quarter \
    --blender "$BLENDER" --cache-dir "$CACHE" \
    --output-dir "$DIR/render_$ARM" > "$DIR/render_$ARM.log" 2>&1 \
    || echo "    FAILED (see $DIR/render_$ARM.log)"
done
