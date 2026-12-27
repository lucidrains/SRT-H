from SRT_H.SRT_H import (
    ACT,
    SRT,
    Losses,
    ValueLosses,
    SRTCommand,
    SRTLosses,
    HighLevelPolicy,
    StateTokenizer,
    CommandsIndexer,
    ActionChunkEnsembler,
    FlowActionDecoder,
    SteeringNetwork,
    compute_action_norm_stats,
)
from SRT_H.value_expert import (
    BinnedValueLayer,
    SinusoidalEmbed,
    AdvantageConditioner,
    ValueQExpert,
    ValueReturn,
    VALUE_ATTN_RULES,
    to_quantiles,
    sample_advantage_quantile,
)
from SRT_H.dagger import (
    EnvAdapter,
    FlowDAgger,
    FlowDAggerTrainer,
    LavaGridEnv,
    launch_dagger_gui,
    register_env_preset,
)
_LAZY_ENV_EXPORTS = ('AppendectomyEnv', 'CholecystectomyEnv', 'InguinalHerniaEnv', 'SuturingEnv', 'VentralHerniaEnv', 'make_env')


def __getattr__(name: str):
    if name in _LAZY_ENV_EXPORTS:
        from SRT_H import envs
        return getattr(envs, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


__all__ = [
    'ACT',
    'SRT',
    'Losses',
    'ValueLosses',
    'SRTCommand',
    'SRTLosses',
    'HighLevelPolicy',
    'StateTokenizer',
    'CommandsIndexer',
    'ActionChunkEnsembler',
    'FlowActionDecoder',
    'SteeringNetwork',
    'compute_action_norm_stats',
    'BinnedValueLayer',
    'SinusoidalEmbed',
    'AdvantageConditioner',
    'ValueQExpert',
    'ValueReturn',
    'VALUE_ATTN_RULES',
    'to_quantiles',
    'sample_advantage_quantile',
    'EnvAdapter',
    'FlowDAgger',
    'FlowDAggerTrainer',
    'LavaGridEnv',
    'launch_dagger_gui',
    'register_env_preset',
    *_LAZY_ENV_EXPORTS,
]
