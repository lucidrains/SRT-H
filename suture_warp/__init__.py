from importlib import import_module

from suture_warp.assets import (
    HOLE_COL_HALF,
    HOLE_DX,
    HOLE_SCHEDULE,
    build_mj_assets,
    build_suture_xml,
    default,
    exists,
)
from suture_warp.env import (
    BimanualSutureEnv,
    NEEDLE_DR_X,
    NEEDLE_DR_Y,
    NEEDLE_DR_YAW,
    WOUND_DR_X,
    WOUND_DR_Y,
    apply_bimanual_delta,
    sample_reset_state,
)
from suture_warp.render import DeformablePigskinNeDO, record_native_video

# lazy knot-tying exports (keeps `suture_warp` free of mlx/torch unless knot modules are used)

_KNOT_EXPORTS = {
    'BatchedKnotPhysics': 'suture_warp.knot_physics',
    'KnotPhysicsConfig': 'suture_warp.knot_physics',
    'N_NODES': 'suture_warp.knot_physics',
    'N_SEGS': 'suture_warp.knot_physics',
    'dvrk_endowrist_barrel_frames_batch': 'suture_warp.knot_physics',
    'is_threaded_through_skin_batch': 'suture_warp.knot_physics',
    'KnotAnalysis': 'suture_warp.topology',
    'classify_knot': 'suture_warp.topology',
    'gauss_linking_number': 'suture_warp.topology',
    'loop_portal_metrics_batch': 'suture_warp.topology',
    'shaft_wrap_count': 'suture_warp.topology',
    'shaft_wrap_count_batch': 'suture_warp.topology',
    'ATOMIC_SKILLS': 'suture_warp.knot_env',
    'TOPO_TARGETS': 'suture_warp.knot_env',
    'BimanualKnotEnv': 'suture_warp.knot_env',
    'FilamentResetState': 'suture_warp.knot_env',
    'apply_knot_delta': 'suture_warp.knot_env',
    'mirror_action': 'suture_warp.knot_env',
    'mirror_obs': 'suture_warp.knot_env',
    'sample_atomic_reset_state': 'suture_warp.knot_env',
    'sample_compose_reset_state': 'suture_warp.knot_env',
    'verify_topo_target': 'suture_warp.knot_env',
    'BatchedSkillComposerEnv': 'suture_warp.knot_composer',
    'HierarchicalComposerPolicy': 'suture_warp.knot_composer',
    'KnotActorCritic': 'suture_warp.knot_composer',
    'KnotSkillBank': 'suture_warp.knot_composer',
    'load_atomic_ckpt': 'suture_warp.knot_composer',
    'load_composer_ckpt': 'suture_warp.knot_composer',
    'save_knot_ckpt': 'suture_warp.knot_composer',
    'DynamicSuturePBRScene': 'suture_warp.knot_render',
    'record_composer_video': 'suture_warp.knot_render',
    'record_training_stages_video': 'suture_warp.knot_render',
}


def __getattr__(name: str):
    mod = _KNOT_EXPORTS.get(name)
    if exists(mod):
        return getattr(import_module(mod), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


__all__ = sorted([
    'BimanualSutureEnv',
    'DeformablePigskinNeDO',
    'HOLE_COL_HALF',
    'HOLE_DX',
    'HOLE_SCHEDULE',
    'NEEDLE_DR_X',
    'NEEDLE_DR_Y',
    'NEEDLE_DR_YAW',
    'WOUND_DR_X',
    'WOUND_DR_Y',
    'apply_bimanual_delta',
    'build_mj_assets',
    'build_suture_xml',
    'default',
    'exists',
    'record_native_video',
    'sample_reset_state',
    *_KNOT_EXPORTS,
])
