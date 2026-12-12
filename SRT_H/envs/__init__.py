from SRT_H.envs.appendectomy import (
    APPEND_CORRECTIVE_COMMANDS,
    APPEND_PHASES,
    AppendConfig,
    AppendDemo,
    AppendSim,
    AppendectomyEnv,
    PHASE_TO_RIGHT_TOOL as APPEND_PHASE_TO_RIGHT_TOOL,
    TOOL_CAUTERY as APPEND_TOOL_CAUTERY,
    TOOL_DISSECTOR as APPEND_TOOL_DISSECTOR,
    TOOL_ENDOLOOP as APPEND_TOOL_ENDOLOOP,
    TOOL_NAMES as APPEND_TOOL_NAMES,
    TOOL_SCISSORS as APPEND_TOOL_SCISSORS,
    append_expert_action,
    collect_append_demo,
    render_append_quad,
    run_hemostasis_demo,
    run_unsafe_append_demo,
    srt_append_cameras,
)
from SRT_H.envs.cholecystectomy import (
    CHOLE_CORRECTIVE_COMMANDS,
    CHOLE_PHASES,
    CholeConfig,
    CholeDemo,
    CholeSim,
    CholecystectomyEnv,
    PHASE_TO_RIGHT_TOOL,
    TOOL_CLIP_APPLIER,
    TOOL_DISSECTOR,
    TOOL_NAMES,
    TOOL_SCISSORS,
    chole_expert_action,
    collect_chole_demo,
    render_chole_quad,
    run_unsafe_cut_demo,
    srt_chole_cameras,
)
from SRT_H.envs.common import SEG_NAMES, SRT_CAMERA_NAMES
from SRT_H.envs.suturing import (
    KNOT_TIE_PHASES,
    ClosedLoopDemo,
    KnotAnalysis,
    SutureConfig,
    SutureSim,
    SuturingEnv,
    classify_knot,
    collect_knot_tie_demo,
    render_multiview_quad,
    srt_suture_cameras,
)

DEFAULT_ENV = 'cholecystectomy'

ENV_REGISTRY = {
    'cholecystectomy': CholecystectomyEnv,
    'appendectomy': AppendectomyEnv,
    'suturing': SuturingEnv,
}

def make_env(name: str = DEFAULT_ENV, **kwargs):
    assert name in ENV_REGISTRY, f'unknown surgical env `{name}`, expected one of {tuple(ENV_REGISTRY)}'
    return ENV_REGISTRY[name](**kwargs)
