from __future__ import annotations
from collections import namedtuple
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn, cat, stack, Tensor, tensor, pi
from torch.nn import Module, Parameter, Identity, Linear, Sequential

from x_transformers import Encoder, AttentionPool

import einx
from einops import rearrange, repeat, einsum, reduce, pack
from einops.layers.torch import Rearrange

from vit_pytorch.accept_video_wrapper import AcceptVideoWrapper

from bidirectional_cross_attention import BidirectionalCrossAttentionTransformer as BiCrossAttnTransformer

from rectified_flow_pytorch.nano_flow import NanoFlow

from torch_einops_utils import masked_mean, temp_eval
from torch_einops_utils.shape import shape, size

from SRT_H.value_expert import (
    AdvantageConditioner,
    ValueQExpert,
    ValueReturn,
    project_guidance,
)

import numpy as np
from autofaiss import build_index

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def l2norm(t):
    return F.normalize(t, dim = -1)

def batcher(arr, batch):
    for i in range(0, len(arr), batch):
        yield arr[i:(i + batch)]

def compute_action_norm_stats(actions: Tensor, eps = 1e-6) -> Tensor:
    flat = rearrange(actions.float(), '... d -> (...) d')
    mean = flat.mean(dim = 0)
    std = flat.std(dim = 0, unbiased = False).clamp(min = eps)
    return stack((mean, std), dim = 0)

class ActionChunkEnsembler:
    def __init__(self, k: float | None = 0.01):
        self.k = k
        self.reset()

    def reset(self):
        self._step = 0
        self._chunks: list[tuple[int, Tensor]] = []

    def step(self, chunk: Tensor | None = None) -> Tensor:
        t = self._step

        if exists(chunk):
            self._chunks.append((t, chunk.detach()))

        self._chunks = [(s, ch) for s, ch in self._chunks if s <= t < s + ch.shape[-2]]
        assert len(self._chunks) > 0, f'no action chunk covers timestep {t}'

        if not exists(self.k):
            s, ch = self._chunks[-1]
            action = ch[..., t - s, :]
        else:
            preds = stack([ch[..., t - s, :] for s, ch in self._chunks], dim = 0)
            weights = torch.exp(-self.k * torch.arange(len(self._chunks), device = preds.device, dtype = preds.dtype))
            weights = weights / weights.sum()
            action = einsum(preds, weights, 'n ..., n -> ...')

        self._step += 1
        return action

# frequency-aware flow matching helpers
# https://arxiv.org/abs/2606.20135

def freq_aware_fm_forward_transform(actions, freq_coeff_cutoff): # M in the paper
    n, device = size(actions, '... [n] d'), actions.device
    j = torch.arange(freq_coeff_cutoff + 1, device = device)
    t = torch.arange(n, device = device)

    freqs = torch.outer(j, 2 * t + 1) * pi / (2 * n)
    basis = torch.cos(freqs)

    return einsum(actions, basis, '... n d, m n -> ... m d') * (2 / n)

def freq_aware_fm_inverse_transform(coeffs, n):
    m_plus_1, device = size(coeffs, '... [m] d'), coeffs.device

    j = torch.arange(m_plus_1, device = device)
    t = torch.arange(n, device = device)

    freqs = torch.outer(2 * t + 1, j) * pi / (2 * n)
    basis = torch.cos(freqs)

    coeffs = coeffs.clone()
    coeffs[..., 0, :] *= 0.5

    return einsum(coeffs, basis, '... m d, n m -> ... n d')

def freq_aware_fm_loss_fn(action_chunk_len, weight_vel = 1.):

    def loss_fn(pred, target, reduction = 'mean'):
        assert reduction in ('mean', 'none'), f'reduction must be one of `mean` or `none`'

        m_plus_1, device, dtype = size(pred, '... [m] d'), pred.device, pred.dtype
        j = torch.arange(m_plus_1, device = device, dtype = dtype)
        omega = j * pi / action_chunk_len

        # l2 velocity error in time domain simplifies to diagonal omega squared weighting on dct coefficients
        loss_weights = 1. + weight_vel * (omega ** 2)

        mse = F.mse_loss(pred, target, reduction = 'none')

        if reduction == 'none':
            return einx.multiply('... m d, m -> ... m d', mse, loss_weights)

        # weights act as a non boolean mask for masked_mean, whose sum is the denominator

        loss_weights = rearrange(loss_weights, 'm -> 1 m 1')

        return masked_mean(mse, mask = loss_weights)

    return loss_fn

# function uses autofaiss (or exact cosine fallback) to build the commands embedding index

class CommandsIndexer(Module):
    def __init__(
        self,
        commands: list[str],
        model = None,
        command_embeds: Tensor | None = None,
        embed_batch_size = 32,
        embed_on_device = None,
        use_faiss = True
    ):
        super().__init__()

        self.commands = list(commands)

        if not exists(command_embeds):
            if not exists(model):
                model = DistilBert()

                if exists(embed_on_device):
                    model = model.to(embed_on_device)

            command_embeds = cat([model(commands_batch).cpu() for commands_batch in batcher(self.commands, embed_batch_size)])
        else:
            command_embeds = command_embeds.detach().float().cpu()

        assert len(self.commands) == command_embeds.shape[0], 'number of commands must match `command_embeds`'

        self.indexer = None
        self.index_info = None

        if use_faiss and len(self.commands) >= 4:
            self.indexer, self.index_info = build_index(command_embeds.numpy().astype(np.float32), save_on_disk = False)

        self.register_buffer('command_embeds', command_embeds.float())

    def forward(
        self,
        embed, # (b d)
        return_strings = False,
        return_indices = False
    ):
        device = self.command_embeds.device

        if exists(self.indexer):
            _, index = self.indexer.search(embed.detach().float().cpu().numpy(), 1)
            index = rearrange(torch.from_numpy(index), 'b 1 -> b').to(device).long()
        else:
            sim = einsum(l2norm(embed.to(device)), l2norm(self.command_embeds), 'b d, n d -> b n')
            index = sim.argmax(dim = -1)

        closest = self.command_embeds[index].to(embed.device)

        if not (return_strings or return_indices):
            return closest

        out = [closest]
        if return_strings:
            out.append([self.commands[int(i)] for i in index])
        if return_indices:
            out.append(index.to(embed.device))
        return tuple(out)

# pretrained model related
# they successfully apply

# 1. efficient net for low level vision
# 2. swin t for high level vision
# 3. distilbert for clinician language feedback

class AcceptVideoSwin(Module):
    def __init__(
        self,
        hub_url = 'SharanSMenon/swin-transformer-hub',
        model_name = 'swin_tiny_patch4_window7_224',
        dim_model = 768,
        max_time_seq_len = 8 # say 8 frames
    ):
        super().__init__()
        swin = torch.hub.load(hub_url, model_name, pretrained = True)
        swin.avgpool = Identity()
        swin.head = Rearrange('b (d n) -> b n d', d = dim_model)

        self.model = AcceptVideoWrapper(
            swin,
            add_time_pos_emb = True,
            time_seq_len = max_time_seq_len,
            dim_emb = dim_model
        )

    def forward(
        self,
        video
    ):
        embeds = self.model(video)
        return rearrange(embeds, 'b t n d -> b (t n) d')

class EfficientNetImageModel(Module):
    def __init__(
        self,
        hub_url = 'NVIDIA/DeepLearningExamples:torchhub',
        model_name = 'nvidia_efficientnet_b0',
        utils_path = 'nvidia_convnets_processing_utils',
        dim = 1280
    ):
        super().__init__()
        self.dim = dim
        self.patch_size = 32

        net = torch.hub.load(hub_url, model_name, pretrained = True)
        utils = torch.hub.load(hub_url, utils_path)

        net.classifier = Rearrange('b d h w -> b (h w) d') # replace the classifier layer in efficient net
        self.net = net

    def forward(self, images):
        return self.net(images)

class DistilBert(Module):
    def __init__(
        self,
        hf_path = "distilbert/distilbert-base-uncased",
        dim = 768
    ):
        super().__init__()
        from transformers import AutoTokenizer, AutoModelForMaskedLM

        self.dim = dim
        self.tokenizer = AutoTokenizer.from_pretrained(hf_path)
        self.model = AutoModelForMaskedLM.from_pretrained(hf_path)

    def forward(
        self,
        texts: list[str]
    ):
        inputs = self.tokenizer(texts, padding = True, truncation = True, return_tensors = 'pt')

        with torch.no_grad():
            self.model.eval()
            out = self.model(**inputs, output_hidden_states = True)

        return out.hidden_states[-1][:, 0]

# decoding strategies

# 1. DETR queries to prediction with l1 loss

class DETRActionDecoder(Module):
    def __init__(
        self,
        decoder: Module,
        dim,
        dim_action,
        action_chunk_len,
        action_loss_fn = nn.L1Loss(),
        action_queries_init_std: float = 1e-2
    ):
        super().__init__()

        self.action_queries = Parameter(torch.randn(action_chunk_len, dim) * action_queries_init_std)
        self.decoder = decoder
        self.decoder_embed_to_actions = nn.Linear(dim, dim_action)

        self.action_loss_fn = action_loss_fn

    def sample(
        self,
        encoded,
        mask,
        action_cond = None
    ):
        batch = size(encoded, '[b] ...')

        decoder_input = repeat(self.action_queries, 'na d -> b na d', b = batch)

        if exists(action_cond):
            decoder_input = decoder_input + action_cond

        decoded = self.decoder(decoder_input, context = encoded, context_mask = mask)

        pred_actions = self.decoder_embed_to_actions(decoded)
        return pred_actions

    def forward(
        self,
        encoded,
        actions,
        *,
        mask,
        action_cond = None,
        loss_reduction = 'mean'
    ):
        pred_actions = self.sample(encoded, mask, action_cond = action_cond)

        if isinstance(self.action_loss_fn, Module):
            self.action_loss_fn.reduction = loss_reduction
            return self.action_loss_fn(pred_actions, actions)

        return self.action_loss_fn(pred_actions, actions, reduction = loss_reduction)

# 2. Flow matching for decoder (flow / diffusion policy)

class WrappedDecoder(Module):
    def __init__(
        self,
        model: Module,
        dim,
        dim_action,
    ):
        super().__init__()
        self.proj_in = nn.Linear(dim_action, dim)
        self.model = model
        self.proj_out = nn.Linear(dim, dim_action)

    def forward(
        self,
        x,
        *args,
        action_cond = None,
        **kwargs
    ):
        x = self.proj_in(x)

        if exists(action_cond):
            x = x + action_cond

        x = self.model(x, *args, **kwargs)

        x = self.proj_out(x)

        return x

class SteeringNetwork(Module):
    def __init__(
        self,
        dim,
        dim_action,
        action_chunk_len,
        dim_hidden = 256,
        depth = 2
    ):
        super().__init__()
        self.action_chunk_len = action_chunk_len

        layers = []
        dims = (dim, *((dim_hidden,) * depth))

        for dim_in, dim_out in zip(dims[:-1], dims[1:]):
            layers.extend((Linear(dim_in, dim_out), nn.Mish()))

        layers.append(Linear(dims[-1], action_chunk_len * dim_action))

        self.net = Sequential(*layers)

    def forward(
        self,
        encoded,        # (b n d)
        mask = None
    ):
        pooled = masked_mean(encoded, mask = mask, dim = 1)
        return rearrange(self.net(pooled), 'b (n d) -> b n d', n = self.action_chunk_len)

class FlowActionDecoder(Module):
    def __init__(
        self,
        decoder: Module,
        dim,
        dim_action,
        action_chunk_len,
        loss_fn = F.mse_loss,
        steering_net: Module | None = None
    ):
        super().__init__()

        decoder = WrappedDecoder(decoder, dim = dim, dim_action = dim_action)
        self.flow_wrapper = NanoFlow(decoder, data_shape = (action_chunk_len, dim_action), loss_fn = loss_fn)

        self.steering_net = steering_net

    def _predict_vel(self, state, t, encoded, mask, action_cond = None, eps = 1e-5):
        time_kwarg_name = self.flow_wrapper.times_cond_kwarg
        time_kwarg = {time_kwarg_name: t} if exists(time_kwarg_name) else dict()
        return self.flow_wrapper.predict_flow(
            state, t, eps = eps,
            context = encoded, context_mask = mask, action_cond = action_cond,
            **time_kwarg
        )

    @torch.no_grad()
    def sample(
        self,
        encoded,
        mask,
        noise = None,
        steps = 16,
        return_noise = False,
        use_steering = True,
        action_cond = None,
        uncond_encoded = None,
        uncond_mask = None,
        uncond_action_cond = None,
        cond_scale = 0.,
        remove_parallel_component = True,
        keep_parallel_frac = 0.,
        q_grad_fn = None,
        qgf_scale = 0.,
        eps = 1e-5
    ):
        assert 1 <= steps <= self.flow_wrapper.max_timesteps

        if not exists(noise) and use_steering and exists(self.steering_net):
            noise = self.steering_net(encoded, mask = mask)

        batch_size = size(encoded, '[b] ...')
        device, dtype = encoded.device, encoded.dtype

        init = default(noise, torch.randn((batch_size, *self.flow_wrapper.data_shape), device = device, dtype = dtype))
        state = init
        times = torch.linspace(0., 1., steps + 1, device = device, dtype = state.dtype)[:-1]
        delta = 1. / steps

        use_cfg = cond_scale > 0. and exists(uncond_encoded)
        use_qgf = qgf_scale > 0. and exists(q_grad_fn)

        for t in times:
            t_exp = t.expand(batch_size)
            vel = self._predict_vel(state, t_exp, encoded, mask, action_cond = action_cond, eps = eps)

            if use_cfg:
                uncond_vel = self._predict_vel(state, t_exp, uncond_encoded, uncond_mask, action_cond = uncond_action_cond, eps = eps)
                update = vel - uncond_vel

                if remove_parallel_component:
                    update = project_guidance(update, vel, keep_parallel_frac = keep_parallel_frac)

                vel = vel + cond_scale * update

            if use_qgf:
                vel = vel + qgf_scale * q_grad_fn(state + (1. - t) * vel)

            state = state + delta * vel.detach()

        out = self.flow_wrapper.unnormalize_data_fn(state)
        return (out, init) if return_noise else out

    def _integrate_forward(
        self,
        encoded,
        mask,
        noise,
        steps = 16,
        action_cond = None,
        eps = 1e-5
    ):
        batch_size, device = size(encoded, '[b] ...'), encoded.device
        times = torch.linspace(0., 1., steps + 1, device = device, dtype = noise.dtype)[:-1]
        delta = 1. / steps
        state = noise

        for t in times:
            vel = self._predict_vel(state, t.expand(batch_size), encoded, mask, action_cond = action_cond, eps = eps)
            state = state + delta * vel

        return self.flow_wrapper.unnormalize_data_fn(state)

    def action_to_noise_latents(
        self,
        encoded,
        actions,
        mask,
        steps = 16,
        reverse_fixed_point_steps = 5,
        refine_steps = 0,
        refine_lr = 5e-2,
        prior_weight = 1e-3,
        action_cond = None
    ):
        # reverse flow ode - action at t=1 back to noise at t=0

        assert not self.flow_wrapper.predict_clean, 'reverse flow ode requires velocity prediction (`predict_clean = False`)'

        batch_size = size(encoded, '[b] ...')
        latents = self.flow_wrapper.sample(
            batch_size = batch_size,
            image = actions,
            reverse = True,
            steps = steps,
            reverse_fixed_point_steps = reverse_fixed_point_steps,
            context = encoded,
            context_mask = mask,
            action_cond = action_cond
        )

        if refine_steps <= 0:
            return latents

        # optional local latent refinement through the frozen forward flow ode

        enc_det = encoded.detach()
        act_det = actions.detach()
        cond_det = action_cond.detach() if exists(action_cond) else None
        w = latents.detach().clone().requires_grad_(True)

        with torch.enable_grad():
            opt = torch.optim.Adam([w], lr = refine_lr)
            for _ in range(refine_steps):
                pred = self._integrate_forward(enc_det, mask, w, steps = steps, action_cond = cond_det)
                loss = F.mse_loss(pred, act_det) + prior_weight * w.pow(2).mean()
                grad, = torch.autograd.grad(loss, w)
                w.grad = grad
                opt.step()

        return w.detach()

    def steering_loss(
        self,
        encoded,
        actions = None,
        mask = None,
        *,
        noise_targets = None,
        steps = 16,
        reverse_fixed_point_steps = 5,
        prior_weight = 0.,
        action_cond = None
    ):
        assert exists(self.steering_net), '`steering_net` must be passed in to compute `steering_loss`'
        assert exists(actions) ^ exists(noise_targets), 'pass either `actions` or pre-inverted `noise_targets`'

        targets = noise_targets if exists(noise_targets) else self.action_to_noise_latents(
            encoded, actions, mask,
            steps = steps,
            reverse_fixed_point_steps = reverse_fixed_point_steps,
            action_cond = action_cond
        )

        pred = self.steering_net(encoded.detach(), mask = mask)
        loss = F.mse_loss(pred, targets.detach())

        if prior_weight > 0.:
            loss = loss + prior_weight * pred.pow(2).mean()

        return loss

    def forward(
        self,
        encoded,
        actions,
        *,
        mask,
        action_cond = None,
        noise = None,
        times = None,
        loss_reduction = 'mean'
    ):
        if not exists(times) and actions.dtype != torch.float32:
            times = torch.rand(size(actions, '[b] ...'), device = actions.device, dtype = actions.dtype)

        return self.flow_wrapper(
            actions,
            noise = noise,
            times = times,
            context = encoded,
            context_mask = mask,
            action_cond = action_cond,
            loss_reduction = loss_reduction
        )

# ACT - Action Chunking Transformer - Zhou et al.

Losses = namedtuple('Losses', ('action_recon',))
ValueLosses = namedtuple('ValueLosses', ('action_recon', 'value', 'q'))

class ACT(Module):
    def __init__(
        self,
        dim,
        *,
        dim_joint_state,
        action_chunk_len,
        dim_action = 20,
        dim_head = 64,
        dim_style_vector = None,
        dim_lang_condition = None,
        lang_condition_model: Module | None = None,
        heads = 8,
        encoder_depth = 6,
        decoder_depth = 6,
        encoder_kwargs: dict = dict(),
        decoder: dict = dict(),
        decoder_wrapper_kwargs: dict = dict(),
        flow_policy = True,
        xm_candidates = 2,
        action_norm_stats: Tensor | None = None,
        action_norm_eps: float = 1e-6,
        image_model: Module | None = None,
        image_model_dim_emb = None,
        freeze_image_model = True,
        dim_tactile_input = None,
        tactile_self_attn_depth = 2,
        tactile_image_fusion_cross_attn_depth = 2, # ViTacFormer
        max_num_image_frames = 32,
        dropout_video_frame_prob = 0.07, # 7% chance of dropping out a frame during training, regularization mentioned in paper
        video_moss_kwargs: dict | None = None,
        use_freq_aware_fm = False,
        freq_aware_fm_freq_coeff_cutoff = None, # M in the paper
        freq_aware_fm_weight_vel = 1.,
        advantage_cond = False,
        advantage_dropout_prob = 0.,
        has_value_expert = False,
        dim_value_expert = None,
        value_expert: ValueQExpert | None = None,
        value_expert_depth = None,
        value_expert_kwargs: dict = dict(),
        value_loss_weight = 1.,
        **kwargs
    ):
        super().__init__()

        self.dim = dim
        self.dim_action = dim_action
        self.action_chunk_len = action_chunk_len

        self.use_freq_aware_fm = use_freq_aware_fm
        self.freq_aware_fm_freq_coeff_cutoff = default(freq_aware_fm_freq_coeff_cutoff, max(1, action_chunk_len // 3))

        decoder_action_chunk_len = (self.freq_aware_fm_freq_coeff_cutoff + 1) if use_freq_aware_fm else action_chunk_len
        self.decoder_action_chunk_len = decoder_action_chunk_len

        if use_freq_aware_fm:
            freq_aware_fm_loss = freq_aware_fm_loss_fn(action_chunk_len, weight_vel = freq_aware_fm_weight_vel)
            omega = torch.arange(decoder_action_chunk_len, dtype = torch.float) * pi / action_chunk_len
            freq_weight_mean = (1. + freq_aware_fm_weight_vel * (omega ** 2)).mean()
        else:
            freq_weight_mean = tensor(1.)

        self.register_buffer('freq_loss_weight_mean', freq_weight_mean, persistent = False)

        # style vector dimension related

        dim_style_vector = default(dim_style_vector, dim)
        need_style_proj = dim_style_vector != dim

        self.dim_style_vector = dim_style_vector
        self.style_vector_to_token = nn.Linear(dim_style_vector, dim) if need_style_proj else nn.Identity()

        # explorative modeling candidates

        self.xm_candidates = xm_candidates

        # projections

        self.joint_to_token = nn.Linear(dim_joint_state, dim)

        # detr like

        self.encoder = Encoder(
            dim = dim,
            depth = encoder_depth,
            heads = heads,
            attn_dim_head = dim_head,
            use_rmsnorm = True,
            **encoder_kwargs
        )

        self.decoder = Encoder(
            dim = dim,
            depth = decoder_depth,
            heads = heads,
            attn_dim_head = dim_head,
            cross_attend = True,
            use_rmsnorm = True,
            rotary_pos_emb = True,
            **decoder
        )

        # whether to use detr or flow matching for decoding to surgical bot actions

        if flow_policy:
            self.decoder_wrapper = FlowActionDecoder(
                decoder = self.decoder,
                dim_action = dim_action,
                dim = dim,
                action_chunk_len = decoder_action_chunk_len,
                loss_fn = freq_aware_fm_loss if use_freq_aware_fm else F.mse_loss,
                **decoder_wrapper_kwargs
            )

        else:
            self.decoder_wrapper = DETRActionDecoder(
                decoder = self.decoder,
                dim_action = dim_action,
                dim = dim,
                action_chunk_len = decoder_action_chunk_len,
                action_loss_fn = freq_aware_fm_loss if use_freq_aware_fm else nn.L1Loss(),
                **decoder_wrapper_kwargs
            )

        # image model

        image_model_dim_emb = default(image_model_dim_emb, dim)
        need_image_to_state_proj = image_model_dim_emb != dim

        # they used efficient net in the paper, but allow for others

        if not exists(image_model):
            image_model = EfficientNetImageModel()
            image_model_dim_emb = image_model.dim

        # set the image model and the projection to image tokens (state tokens)

        self.image_model = image_model
        self.freeze_image_model = freeze_image_model
        self.to_state_tokens = nn.Linear(image_model_dim_emb, dim) if exists(image_model) and need_image_to_state_proj else nn.Identity()

        if exists(image_model):
            moss_kwargs = dict(dim = image_model_dim_emb, **video_moss_kwargs) if exists(video_moss_kwargs) else None
            self.accept_video_wrapper = AcceptVideoWrapper(image_model, add_time_pos_emb = True, time_seq_len = max_num_image_frames, dim_emb = image_model_dim_emb, moss = moss_kwargs)

        self.dropout_video_frame_prob = dropout_video_frame_prob

        # tactile

        self.to_tactile_tokens = nn.Linear(dim_tactile_input, dim) if exists(dim_tactile_input) else None

        self.tactile_self_attn = Encoder(
            dim = dim,
            depth = tactile_self_attn_depth,
            heads = heads,
            attn_dim_head = dim_head,
            pre_norm_has_final_norm = False
        )

        self.tactile_fuse = BiCrossAttnTransformer(
            dim = dim,
            context_dim = dim,
            heads = heads,
            depth = tactile_image_fusion_cross_attn_depth
        )

        # take care of clinician feedback which is conditioning the state tokens with FiLM

        self.lang_condition_model = lang_condition_model

        self.to_film_scale_offset = None

        if exists(dim_lang_condition) or exists(lang_condition_model):

            if exists(lang_condition_model):
                dim_lang_condition = default(dim_lang_condition, getattr(lang_condition_model, 'dim', None))

            assert exists(dim_lang_condition), f'`dim_lang_condition` not set'

            self.to_film_scale_offset = nn.Linear(dim_lang_condition, dim * 2, bias = False)
            nn.init.zeros_(self.to_film_scale_offset.weight)

        # action (inverse) norm related

        assert not exists(action_norm_stats) or action_norm_stats.shape == (2, dim_action), f'action norm stats must have shape (2, num_actions) - 2 for mean and std'

        self.action_norm_eps = action_norm_eps
        self.register_buffer('action_norm_stats', action_norm_stats)

        # advantage conditioning and value / q expert

        self.value_loss_weight = value_loss_weight

        if exists(value_expert):
            assert value_expert.dim_context == dim, f'expected `value_expert.dim_context` ({value_expert.dim_context}) to match `dim` ({dim})'
            assert value_expert.dim_action == dim_action, f'expected `value_expert.dim_action` ({value_expert.dim_action}) to match `dim_action` ({dim_action})'
            assert not exists(value_expert.dim_joint_state) or value_expert.dim_joint_state == dim_joint_state, f'expected `value_expert.dim_joint_state` ({value_expert.dim_joint_state}) to match `dim_joint_state` ({dim_joint_state})'
            self.value_expert = value_expert
        elif has_value_expert:
            ve_defaults = dict(
                dim = default(dim_value_expert, dim),
                dim_action = dim_action,
                dim_context = dim,
                dim_joint_state = dim_joint_state,
                depth = default(value_expert_depth, decoder_depth),
                heads = heads,
                dim_head = dim_head,
            )
            self.value_expert = ValueQExpert(**{**ve_defaults, **value_expert_kwargs})
        else:
            self.value_expert = None

        self.advantage_conditioner = AdvantageConditioner(
            dim = dim,
            dropout_prob = advantage_dropout_prob
        ) if (advantage_cond or exists(self.value_expert)) else None

        self.register_buffer('zero', tensor(0.), persistent = False)

    @property
    def has_value_expert(self) -> bool:
        return exists(self.value_expert)

    @property
    def can_advantage_cond(self) -> bool:
        return exists(self.advantage_conditioner)

    def _normalize_actions(self, actions):
        if exists(self.action_norm_stats):
            action_mean, action_std = self.action_norm_stats
            actions = (actions - action_mean) / action_std.clamp(min = self.action_norm_eps)

        return actions

    def _to_decoder_actions(self, actions):
        actions = self._normalize_actions(actions)

        if self.use_freq_aware_fm:
            actions = freq_aware_fm_forward_transform(actions, self.freq_aware_fm_freq_coeff_cutoff)

        return actions

    def _from_decoder_to_value_actions(self, actions):
        if self.use_freq_aware_fm:
            actions = freq_aware_fm_inverse_transform(actions, self.action_chunk_len)

        return actions

    def _from_decoder_actions(self, actions):
        actions = self._from_decoder_to_value_actions(actions)

        if exists(self.action_norm_stats):
            action_mean, action_std = self.action_norm_stats
            actions = (actions * action_std) + action_mean

        return actions

    def attach_steering_net(self, dim_hidden = 256, depth = 2):
        assert isinstance(self.decoder_wrapper, FlowActionDecoder), 'steering network requires `flow_policy = True`'
        device = next(self.parameters()).device
        self.decoder_wrapper.steering_net = SteeringNetwork(
            dim = self.dim,
            dim_action = self.dim_action,
            action_chunk_len = self.decoder_action_chunk_len,
            dim_hidden = dim_hidden,
            depth = depth
        ).to(device)
        return self.decoder_wrapper.steering_net

    def _encode_inputs(
        self,
        *,
        joint_state,                 # (b d)
        video = None,                # (b c t h w)
        state_tokens = None,         # (b n d)
        tactile_input = None,        # (b nt dt)
        tactile_tokens = None,       # (b nt d)
        lang_condition = None,       # (b d)
        feedback: list[str] | None = None
    ):
        # take care of video -> image tokens

        assert exists(state_tokens) or exists(video), '`video` or its encoded `state_tokens` must be passed in'
        assert not (exists(video) and not exists(self.image_model)), '`video` cannot be passed in if `image_model` is not set'

        state_mask = None

        if exists(video):
            device = video.device

            assert video.ndim == 5

            images_embeds = self.accept_video_wrapper(video, eval_with_no_grad = self.freeze_image_model)
            state_tokens = self.to_state_tokens(images_embeds)

            b, t, n = shape(state_tokens, '[b] [t] [n] d')
            state_mask = torch.ones((b, t, n), dtype = torch.bool, device = device)

            if self.training:
                dropout_frame = torch.rand((b, t), device = device) < self.dropout_video_frame_prob
                state_mask = einx.logical_and('b t n, b t', state_mask, ~dropout_frame)

            state_tokens = rearrange(state_tokens, 'b t n d -> b (t n) d')

            state_mask = rearrange(state_mask, 'b t n -> b (t n)')

        # if tactile tokens are presented, fuse it with cross attention, as proposed by ViTacFormer - force feedback is becoming a thing

        if exists(tactile_input):
            assert not exists(tactile_tokens) and exists(self.to_tactile_tokens)

            tactile_tokens = self.to_tactile_tokens(tactile_input)

        if exists(tactile_tokens):
            tactile_tokens = self.tactile_self_attn(tactile_tokens)

            state_tokens, tactile_tokens = self.tactile_fuse(state_tokens, tactile_tokens, mask = state_mask)

        # maybe condition state tokens

        assert not (exists(lang_condition) and exists(feedback))

        if exists(feedback):
            assert exists(self.lang_condition_model), f'`lang_condition_model` module must be passed in for direct language conditioning on efficientnet output'

            lang_condition = self.lang_condition_model(feedback)

        if exists(lang_condition):
            assert exists(self.to_film_scale_offset), f'`dim_lang_condition` must be set if doing further conditioning (clinician feedback in this paper)'

            scale, offset = self.to_film_scale_offset(lang_condition).chunk(2, dim = -1)

            scale, offset = tuple(rearrange(t, 'b d -> b 1 d') for t in (scale, offset))

            state_tokens = state_tokens * (scale + 1.) + offset

        # joint token

        joint_tokens = rearrange(self.joint_to_token(joint_state), 'b d -> b 1 d')

        return state_tokens, joint_tokens, state_mask

    def _encode_from_tokens(
        self,
        state_tokens,
        joint_tokens,
        state_mask,
        *,
        style_vector = None,
        num_candidates = 1,
        randn_style = False
    ):
        batch, device = size(state_tokens, '[b] ...'), state_tokens.device

        # handle style vector and explorative modeling (XM)

        if not exists(style_vector):
            randn_or_zeros = torch.randn if randn_style else torch.zeros
            style_vector = randn_or_zeros((batch * num_candidates, self.dim_style_vector), device = device, dtype = state_tokens.dtype)
        elif style_vector.ndim == 1:
            style_vector = repeat(style_vector, 'd -> b d', b = batch)

        style_vector, _ = pack([style_vector], 'b * d')

        if num_candidates > 1:
            repeat_k = lambda t: repeat(t, 'b ... -> (b k) ...', k = num_candidates) if exists(t) else None
            state_tokens, joint_tokens, state_mask = map(repeat_k, (state_tokens, joint_tokens, state_mask))

        style_token = self.style_vector_to_token(style_vector)

        # detr like encoder / decoder

        mask = None

        if exists(state_mask):
            mask = F.pad(state_mask, (1, size(joint_tokens, 'b [n] d')), value = True)

        encoder_input = cat((style_token, state_tokens, joint_tokens), dim = 1)

        return self.encoder(encoder_input, mask = mask), mask

    def encode(
        self,
        *,
        joint_state,                 # (b d)
        video = None,                # (b c t h w)
        state_tokens = None,         # (b n d)
        tactile_input = None,        # (b nt dt)
        tactile_tokens = None,       # (b nt d)
        style_vector = None,         # (d) | (b d)
        lang_condition = None,       # (b d)
        feedback: list[str] | None = None,
        num_candidates = 1,
        randn_style = False
    ):
        state_tokens, joint_tokens, state_mask = self._encode_inputs(
            joint_state = joint_state,
            video = video,
            state_tokens = state_tokens,
            tactile_input = tactile_input,
            tactile_tokens = tactile_tokens,
            lang_condition = lang_condition,
            feedback = feedback
        )
        return self._encode_from_tokens(
            state_tokens, joint_tokens, state_mask,
            style_vector = style_vector,
            num_candidates = num_candidates,
            randn_style = randn_style
        )

    def forward_value_expert(
        self,
        *,
        joint_state,
        actions = None,
        encoded = None,
        mask = None,
        compute_v = True,
        compute_q = True,
        detach_context = False,
        **obs_kwargs
    ) -> ValueReturn:
        assert self.has_value_expert, '`has_value_expert` must be set to True on `ACT`'

        if not exists(encoded):
            encoded, mask = self.encode(joint_state = joint_state, **obs_kwargs)

        norm_actions = self._normalize_actions(actions) if exists(actions) else None

        return self.value_expert(
            encoded,
            context_mask = mask,
            joint_state = joint_state,
            actions = norm_actions,
            compute_v = compute_v,
            compute_q = compute_q,
            detach_context = detach_context
        )

    @torch.no_grad()
    def action_to_noise_latents(
        self,
        actions,
        *,
        steps = 16,
        reverse_fixed_point_steps = 5,
        refine_steps = 0,
        refine_lr = 5e-2,
        prior_weight = 1e-3,
        return_recon = False,
        encoded = None,
        mask = None,
        advantage_quantiles = None,
        **obs_kwargs
    ):
        assert isinstance(self.decoder_wrapper, FlowActionDecoder), '`action_to_noise_latents` requires `flow_policy = True`'

        if not exists(encoded):
            encoded, mask = self.encode(**obs_kwargs)

        action_cond = None
        if exists(self.advantage_conditioner):
            encoded, mask, action_cond, _ = self.advantage_conditioner.condition(encoded, mask, advantage_quantiles)

        decoder_actions = self._to_decoder_actions(actions)
        latents = self.decoder_wrapper.action_to_noise_latents(
            encoded,
            decoder_actions,
            mask,
            steps = steps,
            reverse_fixed_point_steps = reverse_fixed_point_steps,
            refine_steps = refine_steps,
            refine_lr = refine_lr,
            prior_weight = prior_weight,
            action_cond = action_cond
        )

        if not return_recon:
            return latents

        recon = self._from_decoder_actions(self.decoder_wrapper.sample(encoded, mask, noise = latents, steps = steps, action_cond = action_cond))
        return latents, recon

    def steering_loss(
        self,
        actions = None,
        *,
        noise_targets = None,
        steps = 16,
        reverse_fixed_point_steps = 5,
        prior_weight = 0.,
        encoded = None,
        mask = None,
        advantage_quantiles = None,
        **obs_kwargs
    ):
        assert isinstance(self.decoder_wrapper, FlowActionDecoder), '`steering_loss` requires `flow_policy = True`'

        if not exists(encoded):
            with torch.no_grad():
                encoded, mask = self.encode(**obs_kwargs)

        action_cond = None
        if exists(self.advantage_conditioner):
            with torch.no_grad():
                encoded, mask, action_cond, _ = self.advantage_conditioner.condition(encoded, mask, advantage_quantiles)

        if exists(actions):
            actions = self._to_decoder_actions(actions)

        return self.decoder_wrapper.steering_loss(
            encoded,
            actions,
            mask,
            noise_targets = noise_targets,
            steps = steps,
            reverse_fixed_point_steps = reverse_fixed_point_steps,
            prior_weight = prior_weight,
            action_cond = action_cond
        )

    def _sample(
        self,
        state_tokens,
        joint_tokens,
        state_mask,
        *,
        joint_state,
        style_vector = None,
        advantage_quantiles = None,
        noise = None,
        return_noise = False,
        flow_steps = 16,
        use_steering = True,
        cond_scale = 0.,
        remove_parallel_component = True,
        keep_parallel_frac = 0.,
        qgf_scale = 0.
    ):
        use_qgf = qgf_scale > 0.

        assert cond_scale >= 0. and qgf_scale >= 0., '`cond_scale` and `qgf_scale` must be non-negative'
        assert not use_qgf or self.has_value_expert, 'qgf requires `has_value_expert = True`'
        assert not use_qgf or isinstance(self.decoder_wrapper, FlowActionDecoder), 'qgf requires `flow_policy = True`'
        assert not (cond_scale > 0. and not self.can_advantage_cond), 'classifier-free guidance requires `advantage_cond = True` or `has_value_expert = True`'

        base_encoded, base_mask = self._encode_from_tokens(
            state_tokens, joint_tokens, state_mask,
            style_vector = style_vector,
            num_candidates = 1,
            randn_style = False
        )

        dec_encoded, dec_mask, action_cond = base_encoded, base_mask, None
        uncond_encoded = uncond_mask = uncond_action_cond = None

        if exists(self.advantage_conditioner):
            dec_encoded, dec_mask, action_cond, _ = self.advantage_conditioner.condition(base_encoded, base_mask, advantage_quantiles)

            if cond_scale > 0. and self.advantage_conditioner.has_cond(advantage_quantiles):
                assert isinstance(self.decoder_wrapper, FlowActionDecoder), 'classifier-free guidance requires `flow_policy = True`'
                uncond_encoded, uncond_mask, uncond_action_cond = self.advantage_conditioner.uncond(base_encoded, base_mask)

        q_grad_fn = None
        if use_qgf:
            value_encoded, value_mask = (base_encoded, base_mask) if not exists(style_vector) else self._encode_from_tokens(
                state_tokens, joint_tokens, state_mask,
                num_candidates = 1,
                randn_style = False
            )
            unnorm_flow = self.decoder_wrapper.flow_wrapper.unnormalize_data_fn
            to_value_actions = lambda a: self._from_decoder_to_value_actions(unnorm_flow(a))
            q_grad_fn = lambda clean: self.value_expert.q_grad(
                value_encoded, clean,
                context_mask = value_mask,
                joint_state = joint_state,
                action_transform = to_value_actions
            )

        if isinstance(self.decoder_wrapper, FlowActionDecoder):
            out = self.decoder_wrapper.sample(
                dec_encoded,
                dec_mask,
                noise = noise,
                steps = flow_steps,
                return_noise = return_noise,
                use_steering = use_steering,
                action_cond = action_cond,
                uncond_encoded = uncond_encoded,
                uncond_mask = uncond_mask,
                uncond_action_cond = uncond_action_cond,
                cond_scale = cond_scale,
                remove_parallel_component = remove_parallel_component,
                keep_parallel_frac = keep_parallel_frac,
                q_grad_fn = q_grad_fn,
                qgf_scale = qgf_scale
            )
            sampled_actions, sampled_noise = out if return_noise else (out, None)
        else:
            sampled_actions, sampled_noise = self.decoder_wrapper.sample(dec_encoded, dec_mask, action_cond = action_cond), None

        sampled_actions = self._from_decoder_actions(sampled_actions)

        return (sampled_actions, sampled_noise) if return_noise else sampled_actions

    def forward(
        self,
        *,
        joint_state,                 # (b d)
        video = None,                # (b c t h w)
        state_tokens = None,         # (b n d)
        tactile_input = None,        # (b nt dt)
        tactile_tokens = None,       # (b nt d)
        actions = None,              # (b na da)
        style_vector = None,         # (d) | (b d)
        lang_condition = None,       # (b d)
        feedback: list[str] | None = None,
        advantage_quantiles = None,  # float[b] | float in [0, 1]
        rewards = None,              # float[b]
        next_value_probs = None,     # float[b bins]
        dones = None,                # bool[b]
        gamma = 0.99,
        returns = None,              # float[b]
        return_action_loss = None,
        return_value_loss = None,
        return_q_loss = None,
        knowledge_insulate = False,
        loss_reduction = 'mean',
        return_loss_breakdown = False,
        noise = None,
        times = None,
        return_noise = False,
        flow_steps = 16,
        use_steering = True,
        cond_scale = 0.,
        remove_parallel_component = True,
        keep_parallel_frac = 0.,
        qgf_scale = 0.,
        **kwargs
    ):
        has_value_targets = exists(rewards) or exists(returns)
        assert not (has_value_targets and not self.has_value_expert), '`has_value_expert` must be set to True when passing `rewards` or `returns`'
        assert not (exists(advantage_quantiles) and not self.can_advantage_cond), '`advantage_cond` or `has_value_expert` must be set to True when passing `advantage_quantiles`'

        default_value_loss = self.has_value_expert and has_value_targets

        return_action_loss = default(return_action_loss, exists(actions))
        return_value_loss = default(return_value_loss, default_value_loss)
        return_q_loss = default(return_q_loss, default_value_loss and exists(actions))
        train_value = return_value_loss or return_q_loss

        if train_value:
            assert self.has_value_expert, '`has_value_expert` must be set to True to compute value or q loss'
            assert exists(rewards) ^ exists(returns), 'pass either `rewards` (TD) or `returns` (MC) to compute value or q loss'

        is_training = exists(actions) or train_value

        state_tokens, joint_tokens, state_mask = self._encode_inputs(
            joint_state = joint_state,
            video = video,
            state_tokens = state_tokens,
            tactile_input = tactile_input,
            tactile_tokens = tactile_tokens,
            lang_condition = lang_condition,
            feedback = feedback
        )
        batch = size(state_tokens, '[b] ...')

        # if neither actions nor value targets are passed in, sample actions (with optional advantage CFG and QGF)

        if not is_training:
            return self._sample(
                state_tokens, joint_tokens, state_mask,
                joint_state = joint_state,
                style_vector = style_vector,
                advantage_quantiles = advantage_quantiles,
                noise = noise,
                return_noise = return_noise,
                flow_steps = flow_steps,
                use_steering = use_steering,
                cond_scale = cond_scale,
                remove_parallel_component = remove_parallel_component,
                keep_parallel_frac = keep_parallel_frac,
                qgf_scale = qgf_scale
            )

        assert return_action_loss or train_value, 'must compute at least one of action, value, or q loss'
        assert not (return_action_loss and not exists(actions)), '`actions` is required when `return_action_loss = True`'
        assert not (return_q_loss and not exists(actions)), '`actions` is required when `return_q_loss = True`'

        # maybe run value / q expert

        need_on_the_fly_quantile = self.has_value_expert and return_action_loss and not exists(advantage_quantiles)
        run_value_expert = self.has_value_expert and (train_value or need_on_the_fly_quantile)

        value_out = v_loss = q_loss = value_encoded = value_mask = None

        if run_value_expert:
            need_v = return_value_loss or need_on_the_fly_quantile
            need_q = return_q_loss or need_on_the_fly_quantile

            grad_ctx = nullcontext() if train_value else torch.no_grad()
            eval_ctx = nullcontext() if train_value else temp_eval(self.value_expert)

            with grad_ctx, eval_ctx:
                value_encoded, value_mask = self._encode_from_tokens(
                    state_tokens, joint_tokens, state_mask,
                    num_candidates = 1,
                    randn_style = False
                )
                value_out = self.value_expert(
                    value_encoded,
                    context_mask = value_mask,
                    joint_state = joint_state,
                    actions = self._normalize_actions(actions) if need_q else None,
                    compute_v = need_v,
                    compute_q = need_q,
                    detach_context = knowledge_insulate and train_value
                )

            if train_value:
                v_loss, q_loss = self.value_expert.loss_fn(
                    value_out,
                    rewards = rewards,
                    next_value_probs = next_value_probs,
                    dones = dones,
                    gamma = gamma,
                    returns = returns,
                    return_value_loss = return_value_loss,
                    return_q_loss = return_q_loss,
                    reduction = loss_reduction
                )

        zero = repeat(self.zero, '-> b', b = batch) if loss_reduction == 'none' else self.zero

        if not return_action_loss:
            v_loss, q_loss = default(v_loss, zero), default(q_loss, zero)
            total_loss = (v_loss + q_loss) * self.value_loss_weight
            return (total_loss, ValueLosses(zero, v_loss, q_loss)) if return_loss_breakdown else total_loss

        # encode for action decoder

        num_candidates = self.xm_candidates if (self.training and not exists(style_vector)) else 1
        has_multiple_candidates = num_candidates > 1
        randn_style = self.training and not exists(style_vector)

        can_reuse_encoded = (
            exists(value_encoded) and
            not randn_style and
            not exists(style_vector) and
            (train_value or knowledge_insulate or not torch.is_grad_enabled())
        )

        encoded, mask = (value_encoded, value_mask) if can_reuse_encoded else self._encode_from_tokens(
            state_tokens, joint_tokens, state_mask,
            style_vector = style_vector,
            num_candidates = num_candidates,
            randn_style = randn_style
        )

        if knowledge_insulate:
            encoded = encoded.detach()

        # maybe continuous quantile advantage conditioning

        action_cond = adv_weights = None

        if exists(self.advantage_conditioner):
            on_the_fly = exists(value_out) and exists(value_out.quantile) and not exists(advantage_quantiles)
            raw_quantiles = value_out.quantile.detach() if on_the_fly else advantage_quantiles
            should_sample = self.training and (on_the_fly or exists(advantage_quantiles))

            encoded, mask, action_cond, adv_weights = self.advantage_conditioner.condition(
                encoded, mask, raw_quantiles,
                sample = should_sample,
                num_candidates = num_candidates
            )

        # take care of training loss
        # if XM candidates > 1, evaluate candidate losses and pick winner (min loss)

        dec_actions = repeat(actions, 'b ... -> (b k) ...', k = num_candidates) if has_multiple_candidates else actions
        dec_actions = self._to_decoder_actions(dec_actions)

        need_per_sample = has_multiple_candidates or exists(adv_weights) or loss_reduction == 'none'
        dec_kwargs = dict(mask = mask, action_cond = action_cond, loss_reduction = 'none' if need_per_sample else loss_reduction)

        if isinstance(self.decoder_wrapper, FlowActionDecoder):
            if exists(noise) and has_multiple_candidates:
                if noise.ndim == dec_actions.ndim + 1:
                    assert noise.shape[1] == num_candidates, f'expected {num_candidates} noise candidates, got {noise.shape[1]}'
                    dec_noise = rearrange(noise, 'b k ... -> (b k) ...')
                else:
                    dec_noise = repeat(noise, 'b ... -> (b k) ...', k = num_candidates)
            else:
                dec_noise = noise
            dec_times = repeat(times, 'b ... -> (b k) ...', k = num_candidates) if (exists(times) and has_multiple_candidates) else times
            dec_kwargs.update(noise = dec_noise, times = dec_times)

        action_loss = self.decoder_wrapper(encoded, dec_actions, **dec_kwargs)

        if has_multiple_candidates:
            candidate_losses = reduce(action_loss, '(b k) ... -> b k', 'mean', b = batch, k = num_candidates)
            action_loss = candidate_losses.amin(dim = -1) / self.freq_loss_weight_mean
        elif need_per_sample:
            action_loss = reduce(action_loss, 'b ... -> b', 'mean') / self.freq_loss_weight_mean

        if exists(adv_weights):
            action_loss = action_loss * adv_weights

        if need_per_sample and loss_reduction == 'mean':
            action_loss = action_loss.mean()

        if not train_value:
            return (action_loss, Losses(action_loss)) if return_loss_breakdown else action_loss

        v_loss, q_loss = default(v_loss, zero), default(q_loss, zero)
        total_loss = action_loss + (v_loss + q_loss) * self.value_loss_weight

        return (total_loss, ValueLosses(action_loss, v_loss, q_loss)) if return_loss_breakdown else total_loss

# high level transformer
# their high-level policy is a SWiN that takes in images, passes through attention layers to yield a language embedding

class HighLevelPolicy(Module):
    def __init__(
        self,
        dim_language_embed = 768, # dimension if distilbert
        transformer: Module | dict = dict(
            dim = 768,
            attn_dim_head = 64,
            heads = 8,
            depth = 4
        ),
        video_encoder: Module | None = None,
        use_video_encoder = True,
        dim_joint_state: int | None = None,
        dim_tactile_input: int | None = None,
        attn_pool_heads = 8,
        attn_pool_dim_head = 64,
        task_loss_weight = 0.4,
        is_corrective_loss_weight = 0.3,
        corrective_motion_loss_weight = 0.3
    ):
        super().__init__()

        if use_video_encoder and not exists(video_encoder):
            video_encoder = AcceptVideoSwin()

        self.accept_video_wrapper = video_encoder

        if isinstance(transformer, dict):
            transformer = Encoder(**transformer)

        self.transformer = transformer

        self.dim = transformer.dim
        self.dim_language_embed = dim_language_embed

        self.joint_to_token = nn.Linear(dim_joint_state, self.dim) if exists(dim_joint_state) else None
        self.tactile_to_token = nn.Linear(dim_tactile_input, self.dim) if exists(dim_tactile_input) else None

        self.attn_pooler = AttentionPool(
            dim_language_embed,
            num_pooled_tokens = 3,
            dim_context = transformer.dim,
            heads = attn_pool_heads,
            dim_head = attn_pool_dim_head
        )

        self.to_corrective_pred = nn.Sequential(
            nn.Linear(dim_language_embed, 1),
            Rearrange('... 1 -> ...'),
            nn.Sigmoid()
        )

        # loss related

        self.task_loss_weight = task_loss_weight
        self.is_corrective_loss_weight = is_corrective_loss_weight
        self.corrective_motion_loss_weight = corrective_motion_loss_weight

        self.register_buffer('zero', tensor(0.), persistent = False)

    def _encode_inputs(
        self,
        video = None,
        state_tokens = None,
        joint_state = None,
        tactile_input = None
    ):
        parts = []

        if exists(video):
            assert exists(self.accept_video_wrapper), '`video_encoder` must be set to encode `video`'
            parts.append(self.accept_video_wrapper(video))

        if exists(state_tokens):
            parts.append(state_tokens)

        if exists(joint_state) and exists(self.joint_to_token):
            joint_tokens, _ = pack([self.joint_to_token(joint_state)], 'b * d')
            parts.append(joint_tokens)

        if exists(tactile_input) and exists(self.tactile_to_token):
            tactile_tokens, _ = pack([self.tactile_to_token(tactile_input)], 'b * d')
            parts.append(tactile_tokens)

        assert len(parts) > 0, 'pass at least one of `video`, `state_tokens`, `joint_state`, or `tactile_input`'
        return cat(parts, dim = 1)

    def forward(
        self,
        video = None,
        task_embeds = None, # (n d) | (b total_commands d)
        task_labels = None,
        is_corrective_labels = None, # (b)
        correct_motion_embeds = None, # (n d) | (b total_corr_motions d) - they only had 18
        correct_motion_labels = None,
        temperature = 1.,
        *,
        state_tokens = None,
        joint_state = None,
        tactile_input = None
    ):
        tokens = self._encode_inputs(
            video = video,
            state_tokens = state_tokens,
            joint_state = joint_state,
            tactile_input = tactile_input
        )
        batch, device = size(tokens, '[b] ...'), tokens.device

        attended = self.transformer(tokens)

        embeds = self.attn_pooler(attended).unbind(dim = 1)

        if not (exists(task_embeds) and exists(task_labels)):
            return embeds

        pred_task_embed, is_corrective_embed, pred_correct_motion_embeds = embeds

        if task_embeds.ndim == 2:
            task_embeds = repeat(task_embeds, 'n d -> b n d', b = batch)

        pred_task_logits = einsum(l2norm(pred_task_embed), l2norm(task_embeds), 'b d, b n d -> b n') / temperature

        # interesting technique where they scale the task loss by the l1 loss of the labels - explanation in High-level policy section (near eq 1) - 2.5% improvement

        task_ce_per_sample = F.cross_entropy(pred_task_logits, task_labels, reduction = 'none')

        batch_arange = torch.arange(batch, device = device)
        target_task_embed = task_embeds[batch_arange, task_labels]

        l1_dist_matrix = F.l1_loss(pred_task_embed, target_task_embed, reduction = 'none')

        l1_dist_per_sample = reduce(l1_dist_matrix, '... d -> ...', 'mean').detach()

        task_loss = masked_mean(task_ce_per_sample, mask = l1_dist_per_sample)

        # is corrective

        is_corrective_loss = self.zero

        if exists(is_corrective_labels):
            is_corrective_pred = self.to_corrective_pred(is_corrective_embed)

            is_corrective_loss = F.binary_cross_entropy(
                is_corrective_pred,
                is_corrective_labels.float()
            )

        # corrective motion labels

        correct_motion_loss = self.zero

        if exists(correct_motion_labels) and exists(correct_motion_embeds):
            if correct_motion_embeds.ndim == 2:
                correct_motion_embeds = repeat(correct_motion_embeds, 'n d -> b n d', b = batch)

            correct_motion_logits = einsum(l2norm(pred_correct_motion_embeds), l2norm(correct_motion_embeds), 'b d, b n d -> b n') / temperature

            if exists(is_corrective_labels):
                corr_mask = is_corrective_labels.bool()
                if corr_mask.any():
                    correct_motion_loss = F.cross_entropy(
                        correct_motion_logits[corr_mask],
                        correct_motion_labels[corr_mask]
                    )
            else:
                correct_motion_loss = F.cross_entropy(
                    correct_motion_logits,
                    correct_motion_labels
                )

        # return total loss and loss breakdown

        total_loss = (
            task_loss * self.task_loss_weight +
            is_corrective_loss * self.is_corrective_loss_weight +
            correct_motion_loss * self.corrective_motion_loss_weight
        )

        loss_breakdown = (task_loss, is_corrective_loss, correct_motion_loss)

        return total_loss, loss_breakdown

# hierarchical SRT-H composition

SRTCommand = namedtuple('SRTCommand', ('embed', 'commands', 'is_corrective_prob', 'is_corrective', 'task_indices', 'corrective_indices'))
SRTLosses = namedtuple('SRTLosses', ('low_level', 'high_level', 'high_level_breakdown'))

def maybe_build_indexer(
    commands: CommandsIndexer | list[str] | None,
    command_embeds: Tensor | None,
    lang_model: Module | None,
    use_faiss: bool
) -> CommandsIndexer | None:
    if not exists(commands) or isinstance(commands, CommandsIndexer):
        return commands
    return CommandsIndexer(commands, model = lang_model, command_embeds = command_embeds, use_faiss = use_faiss)

def gather_command_embeds(bank: Tensor, labels: Tensor) -> Tensor:
    if bank.ndim == 2:
        return bank[labels]
    return bank[torch.arange(labels.shape[0], device = labels.device), labels]

class StateTokenizer(Module):
    def __init__(
        self,
        dim_joint: int,
        dim: int,
        *,
        dim_tactile: int = 0,
        num_tokens: int = 8,
        hidden_mult: int = 2,
        pos_emb_init_std: float = 1e-2
    ):
        super().__init__()
        dim_in = dim_joint + dim_tactile
        dim_hidden = dim * hidden_mult

        self.net = Sequential(
            nn.LayerNorm(dim_in),
            Linear(dim_in, dim_hidden),
            nn.SiLU(),
            Linear(dim_hidden, num_tokens * dim),
            Rearrange('b (n d) -> b n d', n = num_tokens),
            nn.LayerNorm(dim)
        )
        self.pos_emb = Parameter(torch.randn(num_tokens, dim) * pos_emb_init_std)

    def forward(
        self,
        joint_state: Tensor,
        tactile_input: Tensor | None = None
    ) -> Tensor:
        if exists(tactile_input):
            if tactile_input.ndim == 3:
                tactile_input = reduce(tactile_input, 'b n d -> b d', 'mean')
            x = cat((joint_state, tactile_input), dim = -1)
        else:
            x = joint_state

        return self.net(x) + self.pos_emb

class SRT(Module):
    def __init__(
        self,
        low_level_policy: ACT,
        high_level_policy: HighLevelPolicy | None = None,
        *,
        state_tokenizer: Module | None = None,
        task_commands: CommandsIndexer | list[str] | None = None,
        corrective_commands: CommandsIndexer | list[str] | None = None,
        task_command_embeds: Tensor | None = None,
        corrective_command_embeds: Tensor | None = None,
        lang_model: Module | None = None,
        use_faiss: bool = True,
        corrective_threshold: float = 0.5,
        high_level_freq: int = 1,
        low_level_query_freq: int = 1,
        temporal_ensemble_k: float | None = 0.01,
        high_level_loss_weight: float = 1.,
        low_level_loss_weight: float = 1.
    ):
        super().__init__()

        self.low_level_policy = low_level_policy
        self.high_level_policy = high_level_policy
        self.state_tokenizer = state_tokenizer
        self.lang_model = default(lang_model, getattr(low_level_policy, 'lang_condition_model', None))

        self.task_indexer = maybe_build_indexer(task_commands, task_command_embeds, self.lang_model, use_faiss)
        self.corrective_indexer = maybe_build_indexer(corrective_commands, corrective_command_embeds, self.lang_model, use_faiss)

        self.corrective_threshold = corrective_threshold
        self.high_level_freq = max(1, int(high_level_freq))
        self.low_level_query_freq = max(1, int(low_level_query_freq))
        self.high_level_loss_weight = high_level_loss_weight
        self.low_level_loss_weight = low_level_loss_weight

        self.ensembler = ActionChunkEnsembler(k = temporal_ensemble_k)
        self.reset_rollout()

        self.register_buffer('zero', tensor(0.), persistent = False)

    @property
    def has_language_conditioning(self) -> bool:
        return exists(self.low_level_policy.to_film_scale_offset)

    def reset_rollout(self):
        self._rollout_step = 0
        self._cached_command: SRTCommand | None = None
        self.ensembler.reset()

    def _bank(self, embeds: Tensor | None, indexer: CommandsIndexer | None, device: torch.device) -> Tensor | None:
        return embeds if exists(embeds) else (indexer.command_embeds.to(device) if exists(indexer) else None)

    def _split_obs(self, obs: dict) -> tuple[dict, dict]:
        ll = dict(obs)
        if not exists(ll.get('video')) and not exists(ll.get('state_tokens')) and exists(self.state_tokenizer):
            ll['state_tokens'] = self.state_tokenizer(ll['joint_state'], ll.get('tactile_input'))
        hl_video = default(ll.pop('high_level_video', None), ll.get('video'))
        hl_tokens = default(ll.pop('high_level_state_tokens', None), None if exists(hl_video) else ll.get('state_tokens'))
        hl = dict(video = hl_video, state_tokens = hl_tokens, joint_state = ll.get('joint_state'), tactile_input = ll.get('tactile_input'))
        return hl, ll

    def _resolve_override(self, lang_condition, feedback, device):
        if exists(feedback) and not exists(self.low_level_policy.lang_condition_model) and exists(self.lang_model):
            return self.lang_model(feedback).to(device), None
        return lang_condition, feedback

    def predict_command(self, *, snap_to_index: bool = True, **obs) -> SRTCommand:
        assert exists(self.high_level_policy), '`high_level_policy` must be set to predict language commands'

        hl_obs, _ = self._split_obs(obs)
        pred_task, is_corr_embed, pred_corr = self.high_level_policy(**hl_obs)
        is_corr_prob = self.high_level_policy.to_corrective_pred(is_corr_embed)
        use_corr = (is_corr_prob > self.corrective_threshold) if exists(self.corrective_indexer) else torch.zeros_like(is_corr_prob, dtype = torch.bool)

        def snap(pred, indexer):
            return indexer(pred, return_strings = True, return_indices = True) if (snap_to_index and exists(indexer)) else (pred, None, None)

        task_embed, task_strings, task_indices = snap(pred_task, self.task_indexer)
        corr_embed, corr_strings, corr_indices = snap(pred_corr, self.corrective_indexer)

        selected_embed = torch.where(rearrange(use_corr, 'b -> b 1'), corr_embed, task_embed)
        selected_strings = None
        if exists(task_strings):
            selected_strings = [
                corr_strings[i] if (bool(use_corr[i]) and exists(corr_strings)) else task_strings[i]
                for i in range(pred_task.shape[0])
            ]

        return SRTCommand(selected_embed, selected_strings, is_corr_prob, use_corr, task_indices, corr_indices)

    def _resolve_command(self, hl_obs, lang_condition, feedback, device, snap_to_index = True):
        cmd_info = None
        ll_lang, ll_feedback = self._resolve_override(lang_condition, feedback, device)

        if not exists(ll_lang) and not exists(ll_feedback) and exists(self.high_level_policy) and self.has_language_conditioning:
            cmd_info = self.predict_command(**hl_obs, snap_to_index = snap_to_index)
            ll_lang = cmd_info.embed

        return ll_lang, ll_feedback, cmd_info

    def forward_value_expert(
        self,
        *,
        actions = None,
        lang_condition = None,
        feedback: list[str] | None = None,
        snap_to_index: bool = True,
        compute_v: bool = True,
        compute_q: bool = True,
        detach_context: bool = False,
        **obs
    ) -> ValueReturn:
        hl_obs, ll_obs = self._split_obs(obs)
        assert exists(ll_obs.get('joint_state')), '`joint_state` is required for `forward_value_expert`'

        ll_lang, ll_feedback, _ = self._resolve_command(hl_obs, lang_condition, feedback, ll_obs['joint_state'].device, snap_to_index = snap_to_index)

        return self.low_level_policy.forward_value_expert(
            **ll_obs,
            actions = actions,
            lang_condition = ll_lang,
            feedback = ll_feedback,
            compute_v = compute_v,
            compute_q = compute_q,
            detach_context = detach_context
        )

    def forward(
        self,
        *,
        actions = None,
        lang_condition = None,
        feedback: list[str] | None = None,
        task_embeds = None,
        task_labels = None,
        is_corrective_labels = None,
        correct_motion_embeds = None,
        correct_motion_labels = None,
        temperature = 1.,
        snap_to_index: bool = True,
        return_loss_breakdown: bool = False,
        return_command_info: bool = False,
        **obs
    ):
        hl_obs, ll_obs = self._split_obs(obs)
        has_ll_value_targets = exists(ll_obs.get('rewards')) or exists(ll_obs.get('returns'))
        train_ll = exists(actions) or has_ll_value_targets or bool(ll_obs.get('return_value_loss')) or bool(ll_obs.get('return_q_loss'))

        if train_ll or exists(task_labels):
            hl_loss, hl_breakdown, ll_loss = self.zero, None, self.zero

            if exists(self.high_level_policy) and exists(task_labels):
                t_bank = self._bank(task_embeds, self.task_indexer, task_labels.device)
                c_bank = self._bank(correct_motion_embeds, self.corrective_indexer, task_labels.device)
                assert exists(t_bank), 'pass `task_embeds` or configure `task_commands` on `SRT`'

                hl_loss, hl_breakdown = self.high_level_policy(
                    **hl_obs,
                    task_embeds = t_bank,
                    task_labels = task_labels,
                    is_corrective_labels = is_corrective_labels,
                    correct_motion_embeds = c_bank,
                    correct_motion_labels = correct_motion_labels,
                    temperature = temperature
                )

            if train_ll:
                assert exists(ll_obs.get('joint_state')), '`joint_state` is required to train `low_level_policy`'
                device = ll_obs['joint_state'].device

                ll_lang = lang_condition
                if not exists(ll_lang) and not exists(feedback) and self.has_language_conditioning and exists(task_labels):
                    t_bank = self._bank(task_embeds, self.task_indexer, device)
                    if exists(t_bank):
                        ll_lang = gather_command_embeds(t_bank, task_labels)
                        c_bank = self._bank(correct_motion_embeds, self.corrective_indexer, device)
                        if exists(is_corrective_labels) and exists(correct_motion_labels) and exists(c_bank):
                            ll_lang = torch.where(
                                rearrange(is_corrective_labels.bool(), 'b -> b 1'),
                                gather_command_embeds(c_bank, correct_motion_labels),
                                ll_lang
                            )

                ll_loss = self.low_level_policy(**ll_obs, actions = actions, lang_condition = ll_lang, feedback = feedback)

            total_loss = self.low_level_loss_weight * ll_loss + self.high_level_loss_weight * hl_loss
            return (total_loss, SRTLosses(ll_loss, hl_loss, hl_breakdown)) if return_loss_breakdown else total_loss

        assert exists(ll_obs.get('joint_state')), '`joint_state` is required for inference'

        ll_lang, ll_feedback, cmd_info = self._resolve_command(hl_obs, lang_condition, feedback, ll_obs['joint_state'].device, snap_to_index = snap_to_index)

        sampled_actions = self.low_level_policy(**ll_obs, lang_condition = ll_lang, feedback = ll_feedback)
        return (sampled_actions, cmd_info) if return_command_info else sampled_actions

    @torch.no_grad()
    def act(
        self,
        *,
        lang_condition = None,
        feedback: list[str] | None = None,
        snap_to_index: bool = True,
        return_info: bool = False,
        **obs
    ):
        hl_obs, ll_obs = self._split_obs(obs)
        has_override = exists(feedback) or exists(lang_condition)

        if not has_override and exists(self.high_level_policy) and self.has_language_conditioning:
            if not exists(self._cached_command) or (self._rollout_step % self.high_level_freq == 0):
                prev_cmd = self._cached_command
                self._cached_command = self.predict_command(**hl_obs, snap_to_index = snap_to_index)
                if exists(prev_cmd) and prev_cmd.commands != self._cached_command.commands:
                    self.ensembler.reset()

            active_lang, active_feedback = self._cached_command.embed, None
        else:
            active_lang, active_feedback = self._resolve_override(lang_condition, feedback, ll_obs['joint_state'].device)

        chunk = None
        if self._rollout_step % self.low_level_query_freq == 0 or len(self.ensembler._chunks) == 0:
            chunk = self.low_level_policy(**ll_obs, lang_condition = active_lang, feedback = active_feedback)

        action = self.ensembler.step(chunk)
        self._rollout_step += 1

        if not return_info:
            return action

        return action, dict(
            step = self._rollout_step - 1,
            command = self._cached_command if not has_override else None,
            override_feedback = feedback,
            queried_low_level = exists(chunk)
        )
