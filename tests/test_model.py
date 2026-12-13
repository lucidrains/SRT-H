import torch

import pytest
param = pytest.mark.parametrize

@param('pass_custom_style', (False, True))
@param('xm_candidates', (1, 2))
def test_act(
    pass_custom_style,
    xm_candidates
):
    from SRT_H.SRT_H import ACT

    act = ACT(
        dim = 512,
        dim_joint_state = 17,
        action_chunk_len = 16,
        flow_policy = True,
        xm_candidates = xm_candidates
    )

    states = torch.randn(3, 512, 512)
    joint_state = torch.randn(3, 17)

    actions = torch.randn(3, 16, 20)
    style_vector = torch.randn(3, 512) if pass_custom_style else None

    loss = act(
        state_tokens = states,
        joint_state = joint_state,
        actions = actions,
        style_vector = style_vector
    )

    loss.backward()

    # after a lot of data and training ...

    sampled_actions = act(state_tokens = states, joint_state = joint_state, style_vector = style_vector) # (3, 16, 20)

    assert sampled_actions.shape == (3, 16, 20)



@param('tactile', (False, True))
@param('efficient_net', (False, True))
@param('film', (False, True))
@param('action_norm_stats', (False, True))
@param('moss', (False, True))
def test_act_with_image_model(
    tactile,
    efficient_net,
    film,
    action_norm_stats,
    moss
):

    from SRT_H.SRT_H import ACT, DistilBert

    from vit_pytorch import ViT
    from vit_pytorch.extractor import Extractor

    v = ViT(
        image_size = 256,
        patch_size = 32,
        num_classes = 1000,
        dim = 1024,
        depth = 6,
        heads = 16,
        mlp_dim = 2048,
        dropout = 0.1,
        emb_dropout = 0.1
    )

    v = Extractor(v, return_embeddings_only = True)

    stats = torch.randn((2, 20)) if action_norm_stats else None

    act = ACT(
        image_model = v if not efficient_net else None,
        image_model_dim_emb = 1024,
        dim = 512,
        dim_joint_state = 17,
        action_chunk_len = 16,
        dim_tactile_input = 37,
        action_norm_stats = stats,
        lang_condition_model = DistilBert() if film else None,
        video_moss_kwargs = dict() if moss else None
    )

    states = torch.randn(3, 512, 512)
    joint_state = torch.randn(3, 17)

    tactile_input = torch.randn(3, 16, 37) if tactile else None

    actions = torch.randn(3, 16, 20)

    video = torch.randn(3, 3, 2, 224, 224)

    feedback = [
        "that looks ok, please proceed",
        "you forgot to clip the cystic artery",
        "stop, that is the common bile duct, not the cystic duct"
    ]

    loss = act(
        video = video,
        joint_state = joint_state,
        tactile_input = tactile_input,
        feedback = feedback if film else None,
        actions = actions
    )

    loss.backward()

    # after a lot of data and training ...

    sampled_actions = act(state_tokens = states, joint_state = joint_state) # (3, 16, 20)

def test_high_level():
    from SRT_H.SRT_H import HighLevelPolicy

    high_level_policy = HighLevelPolicy()

    video = torch.randn(3, 3, 2, 224, 224)

    dim = high_level_policy.dim

    task_embeds = torch.randn(3, 17, dim)
    task_labels = torch.randint(0, 17, (3,))

    is_corrective_labels = torch.randint(0, 2, (3,))

    correct_motion_embeds = torch.randn(3, 31, dim)
    correct_motion_labels = torch.randint(0, 31, (3,))

    loss, breakdown = high_level_policy(
        video,
        task_embeds = task_embeds,
        task_labels = task_labels,
        is_corrective_labels = is_corrective_labels,
        correct_motion_embeds = correct_motion_embeds,
        correct_motion_labels = correct_motion_labels
    )

    assert loss.numel() == 1

def test_act_freq_aware_fm_flow_policy():
    from SRT_H.SRT_H import ACT

    act = ACT(
        dim = 512,
        dim_joint_state = 17,
        action_chunk_len = 16,
        flow_policy = True,
        use_freq_aware_fm = True
    )

    states = torch.randn(3, 512, 512)
    joint_state = torch.randn(3, 17)

    actions = torch.randn(3, 16, 20)

    loss = act(
        state_tokens = states,
        joint_state = joint_state,
        actions = actions
    )

    loss.backward()

    sampled_actions = act(state_tokens = states, joint_state = joint_state) # (3, 16, 20)

    assert sampled_actions.shape == (3, 16, 20)

def test_freq_aware_fm_loss_reduction():
    from SRT_H.SRT_H import freq_aware_fm_loss_fn

    loss_fn = freq_aware_fm_loss_fn(action_chunk_len = 16)

    pred = torch.randn(3, 6, 20)
    target = torch.randn(3, 6, 20)

    loss = loss_fn(pred, target)
    assert loss.ndim == 0

    loss_none = loss_fn(pred, target, reduction = 'none')
    assert loss_none.shape == pred.shape

    j = torch.arange(pred.shape[-2])
    weights = 1. + (j * torch.pi / 16) ** 2
    weight_sum = weights.sum() * pred.shape[0] * pred.shape[-1]

    assert torch.allclose(loss_none.sum() / weight_sum, loss, atol = 1e-6)

    with pytest.raises(AssertionError):
        loss_fn(pred, target, reduction = 'sum')

def test_freq_aware_fm_transform_identity():
    from SRT_H.SRT_H import freq_aware_fm_forward_transform, freq_aware_fm_inverse_transform

    actions = torch.randn(2, 16, 20)

    coeffs = freq_aware_fm_forward_transform(actions, 16 - 1) # # max m is chunk_len - 1
    recon_actions = freq_aware_fm_inverse_transform(coeffs, 16)

    assert torch.allclose(actions, recon_actions, atol = 1e-5), 'FAFM forward and inverse transforms must be identity when freq_coeff_cutoff = n - 1'

def test_flow_action_to_noise_latents_roundtrip():
    from SRT_H.SRT_H import FlowActionDecoder

    class ConstantVelocity(torch.nn.Module):
        def forward(self, x, **kwargs):
            return torch.ones_like(x)

    wrapper = FlowActionDecoder(
        decoder = ConstantVelocity(),
        dim = 32,
        dim_action = 20,
        action_chunk_len = 16
    )

    encoded = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5, dtype = torch.bool)

    actions = torch.randn(2, 16, 20)

    # action at t=1 -> noise at t=0 -> action at t=1, exact for a constant velocity field

    latents = wrapper.action_to_noise_latents(encoded, actions, mask, steps = 4)
    assert latents.shape == actions.shape

    reconstructed = wrapper.sample(encoded, mask, noise = latents, steps = 4)
    assert torch.allclose(reconstructed, actions, atol = 1e-5)

def test_flow_steering_network():
    from SRT_H.SRT_H import FlowActionDecoder, SteeringNetwork
    from x_transformers import Encoder

    decoder = Encoder(dim = 32, depth = 1, heads = 4, cross_attend = True)

    steering_net = SteeringNetwork(
        dim = 32,
        dim_action = 20,
        action_chunk_len = 16,
        dim_hidden = 64
    )

    wrapper = FlowActionDecoder(
        decoder = decoder,
        dim = 32,
        dim_action = 20,
        action_chunk_len = 16,
        steering_net = steering_net
    )

    encoded = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5, dtype = torch.bool)

    noise = steering_net(encoded, mask = mask)
    assert noise.shape == (2, 16, 20)

    steered = wrapper.sample(encoded, mask, steps = 2)
    explicit = wrapper.sample(encoded, mask, noise = noise, steps = 2)

    assert torch.allclose(steered, explicit, atol = 1e-6)

    actions = torch.randn(2, 16, 20)

    loss = wrapper.steering_loss(encoded, actions, mask, steps = 2)
    loss.backward()

    assert all(param.grad is not None for param in steering_net.parameters())

def test_act_with_flow_steering():
    from SRT_H.SRT_H import ACT, SteeringNetwork

    act = ACT(
        dim = 64,
        dim_joint_state = 17,
        action_chunk_len = 16,
        flow_policy = True,
        decoder_wrapper_kwargs = dict(
            steering_net = SteeringNetwork(
                dim = 64,
                dim_action = 20,
                action_chunk_len = 16,
                dim_hidden = 64
            )
        )
    ).eval()

    states = torch.randn(3, 8, 64)
    joint_state = torch.randn(3, 17)

    sampled_actions = act(state_tokens = states, joint_state = joint_state)
    assert sampled_actions.shape == (3, 16, 20)

    # steering noise is deterministic - unlike the random noise of the base policy

    sampled_actions_again = act(state_tokens = states, joint_state = joint_state)
    assert torch.allclose(sampled_actions, sampled_actions_again, atol = 1e-6)


def test_compute_action_norm_stats_and_temporal_ensembler():
    from SRT_H.SRT_H import ActionChunkEnsembler, compute_action_norm_stats

    actions = torch.randn(10, 16, 20) * 3.0 + 1.5
    stats = compute_action_norm_stats(actions)
    assert stats.shape == (2, 20)
    assert torch.allclose(stats[0], actions.reshape(-1, 20).mean(dim = 0), atol = 1e-5)

    # Exponential temporal ensembling blends overlapping chunks smoothly
    ens = ActionChunkEnsembler(k = 0.5)
    c0 = torch.zeros(1, 4, 3)
    c1 = torch.ones(1, 4, 3)

    a0 = ens.step(c0)
    assert torch.allclose(a0, torch.zeros(1, 3))

    a1 = ens.step(c1)
    # w0 = exp(0) = 1.0, w1 = exp(-0.5) -> weighted avg strictly between 0 and 1
    expected = float(torch.exp(torch.tensor(-0.5)) / (1.0 + torch.exp(torch.tensor(-0.5))))
    assert torch.allclose(a1, torch.full((1, 3), expected), atol = 1e-5)

    # Open-loop mode (k = None) returns latest chunk's entry directly
    ens_ol = ActionChunkEnsembler(k = None)
    assert torch.allclose(ens_ol.step(c0), torch.zeros(1, 3))
    assert torch.allclose(ens_ol.step(c1), torch.ones(1, 3))


def test_srt_hierarchical_cholecystectomy_train_infer_and_rollout():
    from SRT_H.SRT_H import ACT, HighLevelPolicy, SRT, compute_action_norm_stats

    # Canonical SRT-H gallbladder removal (cholecystectomy) task phases + corrective motions
    task_cmds = [
        'grab gallbladder',
        'retract gallbladder',
        'dissect cystic duct',
        'clip cystic duct',
        'cut cystic duct',
        'clip cystic artery',
        'cut cystic artery',
    ]
    corr_cmds = [
        'move left arm higher',
        'move right arm to the left',
        'open right gripper',
        'close left gripper',
    ]

    dim_lang = 32
    task_embeds = torch.nn.functional.normalize(torch.randn(len(task_cmds), dim_lang), dim = -1)
    corr_embeds = torch.nn.functional.normalize(torch.randn(len(corr_cmds), dim_lang), dim = -1)

    actions = torch.randn(4, 8, 20)
    stats = compute_action_norm_stats(actions)

    low_level = ACT(
        dim = 64,
        dim_joint_state = 24,
        dim_tactile_input = 12,
        dim_lang_condition = dim_lang,
        action_chunk_len = 8,
        dim_action = 20,
        action_norm_stats = stats,
        flow_policy = True,
        use_freq_aware_fm = True,
        image_model = torch.nn.Identity(),
        heads = 4,
        encoder_depth = 2,
        decoder_depth = 2,
    )

    high_level = HighLevelPolicy(
        dim_language_embed = dim_lang,
        transformer = dict(dim = 64, attn_dim_head = 32, heads = 2, depth = 2),
        use_video_encoder = False,
        dim_joint_state = 24,
        dim_tactile_input = 12,
        attn_pool_heads = 2,
        attn_pool_dim_head = 16,
    )

    srt = SRT(
        low_level_policy = low_level,
        high_level_policy = high_level,
        task_commands = task_cmds,
        corrective_commands = corr_cmds,
        task_command_embeds = task_embeds,
        corrective_command_embeds = corr_embeds,
        use_faiss = False,
        high_level_freq = 3,
        low_level_query_freq = 2,
        temporal_ensemble_k = 0.05,
    )

    joint = torch.randn(4, 24)
    tactile = torch.randn(4, 2, 12)
    state_tokens = torch.randn(4, 3, 64)
    task_labels = torch.randint(0, len(task_cmds), (4,))
    is_corr = torch.tensor([0, 1, 0, 1])
    corr_labels = torch.randint(0, len(corr_cmds), (4,))

    # 1. Joint hierarchical training forward + backward
    total_loss, breakdown = srt(
        joint_state = joint,
        state_tokens = state_tokens,
        tactile_input = tactile,
        actions = actions,
        task_labels = task_labels,
        is_corrective_labels = is_corr,
        correct_motion_labels = corr_labels,
        return_loss_breakdown = True,
    )
    assert total_loss.ndim == 0
    assert breakdown.low_level > 0 and breakdown.high_level > 0
    total_loss.backward()

    # 2. Hierarchical chunk inference (HighLevelPolicy -> CommandsIndexer -> FiLM ACT)
    srt.eval()
    with torch.no_grad():
        pred_chunk, cmd = srt(
            joint_state = joint[:2],
            state_tokens = state_tokens[:2],
            tactile_input = tactile[:2],
            return_command_info = True,
        )
    assert pred_chunk.shape == (2, 8, 20)
    assert len(cmd.commands) == 2
    assert all((c in task_cmds or c in corr_cmds) for c in cmd.commands)

    # 3. Stateful multi-rate closed-loop rollout with temporal ensembling & clinician override
    srt.reset_rollout()
    queried_ll = []
    for t in range(6):
        override = corr_embeds[:1] if t == 4 else None
        a_t, info = srt.act(
            joint_state = joint[:1],
            state_tokens = state_tokens[:1],
            tactile_input = tactile[:1],
            lang_condition = override,
            return_info = True,
        )
        assert a_t.shape == (1, 20)
        queried_ll.append(info['queried_low_level'])

    assert queried_ll == [True, False, True, False, True, False]


def test_state_tokenizer_and_srt_learned_state_tokens():
    from SRT_H.SRT_H import ACT, HighLevelPolicy, SRT, StateTokenizer, compute_action_norm_stats

    task_cmds = ['phase a', 'phase b', 'phase c', 'phase d']
    task_embeds = torch.nn.functional.normalize(torch.randn(len(task_cmds), 32), dim = -1)
    actions = torch.randn(4, 4, 20)
    stats = compute_action_norm_stats(actions)

    dim = 48
    tokenizer = StateTokenizer(dim_joint = 81, dim = dim, dim_tactile = 18, num_tokens = 8)
    low_level = ACT(
        dim = dim,
        dim_joint_state = 81,
        dim_tactile_input = 18,
        dim_lang_condition = 32,
        action_chunk_len = 4,
        dim_action = 20,
        action_norm_stats = stats,
        flow_policy = False,
        image_model = torch.nn.Identity(),
        heads = 4,
        dim_head = 16,
        encoder_depth = 1,
        decoder_depth = 1,
    )
    high_level = HighLevelPolicy(
        dim_language_embed = 32,
        transformer = dict(dim = dim, attn_dim_head = 16, heads = 4, depth = 1),
        use_video_encoder = False,
        dim_joint_state = 81,
        dim_tactile_input = 18,
        attn_pool_heads = 4,
        attn_pool_dim_head = 16,
    )
    srt = SRT(
        low_level_policy = low_level,
        high_level_policy = high_level,
        state_tokenizer = tokenizer,
        task_commands = task_cmds,
        task_command_embeds = task_embeds,
        use_faiss = False,
    )

    joint = torch.randn(4, 81)
    tactile = torch.randn(4, 1, 18)
    labels = torch.randint(0, len(task_cmds), (4,))

    loss = srt(joint_state = joint, tactile_input = tactile, actions = actions, task_labels = labels)
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in tokenizer.parameters())

    srt.eval()
    srt.reset_rollout()
    act, info = srt.act(joint_state = joint[:1], tactile_input = tactile[:1], return_info = True)
    assert act.shape == (1, 20) and info['command'].commands[0] in task_cmds

