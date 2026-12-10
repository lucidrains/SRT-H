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
)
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
)

DEFAULT_ENV = 'cholecystectomy'

ENV_REGISTRY = {
    'cholecystectomy': CholecystectomyEnv,
    'suturing': SuturingEnv,
}

def make_env(name: str = DEFAULT_ENV, **kwargs):
    assert name in ENV_REGISTRY, f'unknown surgical env `{name}`, expected one of {tuple(ENV_REGISTRY)}'
    return ENV_REGISTRY[name](**kwargs)
