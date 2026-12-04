// Exact skip-work for vkr_render (perf #5). Every decision is made from bundle
// records before recording, never from pixels:
//
//  (a) EMPTY chunks (sched/chunks.empty: the chunk sees zero world faces) are
//      torch's black frame + +inf depth; the driver fills them without running
//      any chunk pass (lod_select would only rediscover the same fact).
//  (b) DUPLICATE world chunks: a one-frame chunk whose world inputs are
//      byte-identical to the previous rendered frame of the same agent reuses
//      that frame's world outputs (post_encode_u8, zfc) by a device copy. The
//      world passes read exactly: mvp, eye, fwd, sky_inv (frames/), the chunk's
//      vis_ranges (sched/), and tsec -- the latter ONLY through materials whose
//      shading moves with time (water_fancy always; effects with a non-zero
//      pan; vertexlit with a non-zero self-illum scroll; x*0 is exactly 0, so
//      a zero coefficient makes the term time-invariant). tsec is compared only
//      when the chunk's visible faces include such a material. Players, flash
//      and HUD are batch-post passes that still run on every frame, so they
//      need not match.
//  (c) OFF-FRUSTUM player instances: an instance whose conservative world box
//      lies entirely outside one clip plane draws no pixel; its slot is left as
//      zeros (the same degenerate geometry an absent slot already has).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "bundle.hpp"

namespace vkrn {

class SkipPlanner {
public:
    explicit SkipPlanner(Bundle& B);
    // (b): may chunk `ci` reuse the world outputs rendered for chunk `prev`?
    bool world_dup(int ci, int prev);
    bool chunk_timedep(int ci);
    int n_timedep_materials = 0;
private:
    Bundle& B;
    std::vector<int64_t> tprefix_;      // prefix count of time-dependent faces (global rows)
    bool has_ranges_ = false;           // bundle carries sched/vis_ranges
    bool cluster_test_ = false;         // GPU-culled bundle: frustum test on td clusters
    std::vector<std::array<float, 5>> td_clusters_;   // centre_h (4) + radius
    bool rows_eq(const std::string& name, int fa, int fb, size_t bytes);
};

// (c) switch + counter for passes_players (set by main from --no-skip)
extern bool g_skip_pm_cull;
extern long long g_pm_culled;

// (c) conservative player-instance cull: true = box fully outside the frustum.
// pose_bounds = {rh, ymin, ymax} in pose units (source units, pre-placement).
bool instance_outside(const float* mvp, float S, float x, float y, float z,
                      const float* pose_bounds);

}  // namespace vkrn
