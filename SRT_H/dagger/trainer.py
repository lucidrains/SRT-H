from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from SRT_H.SRT_H import ACT, FlowActionDecoder
from SRT_H.dagger.envs import EnvAdapter, default, exists, flat_obs, pad_chunk


def _cat_buffer(items: list[dict[str, Any]], device: torch.device):
    enc = torch.cat([b['encoded'] for b in items], dim = 0).to(device)
    tgt = torch.cat([b['noise_target'] for b in items], dim = 0).to(device)
    mask = torch.cat([b['mask'] for b in items], dim = 0).to(device) if exists(items[0]['mask']) else None
    return enc, mask, tgt


class FlowDAggerTrainer:
    """Pure PyTorch ML engine for FlowDAgger (Murray et al., 2026) and action-free critique steering."""

    def __init__(
        self,
        policy: ACT | None,
        adapter: EnvAdapter,
        *,
        flow_steps: int = 10,
        reverse_fixed_point_steps: int = 5,
        refine_steps: int = 4,
        prior_weight: float = 1e-3,
        lr: float = 2e-3,
        auto_attach_steering: bool = True,
        device: str | torch.device | None = None,
        save_path: str = 'flowdagger_session.pt',
    ):
        self.policy = policy
        self.adapter = adapter
        self.flow_steps = int(adapter.preset.get('flow_steps', flow_steps))
        self.reverse_fixed_point_steps = reverse_fixed_point_steps
        self.refine_steps = refine_steps
        self.prior_weight = prior_weight
        self.lr = lr
        self.save_path = save_path

        if exists(policy):
            self.device = torch.device(device) if exists(device) else next(policy.parameters()).device
            is_flow = isinstance(policy.decoder_wrapper, FlowActionDecoder)
            if auto_attach_steering and is_flow and not exists(policy.decoder_wrapper.steering_net):
                policy.attach_steering_net()
            policy.eval()
        else:
            self.device = torch.device(default(device, 'cpu'))

        self.interventions: dict[tuple[int, int], dict[str, Any]] = {}
        self.critiques: dict[tuple[int, int], dict[str, Any]] = {}
        self.autonomous: list[dict[str, Any]] = []
        self.loss_history: list[float] = []
        self._steering_history: list[dict[str, torch.Tensor]] = []

    @property
    def is_flow_dagger(self) -> bool:
        return (
            exists(self.policy)
            and isinstance(self.policy.decoder_wrapper, FlowActionDecoder)
            and exists(self.policy.decoder_wrapper.steering_net)
        )

    @property
    def can_revert(self) -> bool:
        return self.is_flow_dagger and bool(self._steering_history)

    @property
    def steering_param_count(self) -> int:
        if not self.is_flow_dagger:
            return 0
        return sum(p.numel() for p in self.policy.decoder_wrapper.steering_net.parameters())

    @property
    def base_param_count(self) -> int:
        if not exists(self.policy):
            return 0
        return sum(p.numel() for p in self.policy.parameters()) - self.steering_param_count

    def obs_kwargs(self, obs, *, feedback: str | None = None) -> dict[str, Any]:
        joint = torch.as_tensor(flat_obs(obs), dtype = torch.float32, device = self.device).reshape(1, -1)
        kw: dict[str, Any] = {'joint_state': joint}

        video = self.adapter.video_tensor()
        if exists(video):
            kw['video'] = video.to(self.device)
        elif exists(self.policy):
            kw['state_tokens'] = torch.zeros(1, 1, self.policy.dim, device = self.device)

        has_lang = exists(self.policy) and exists(getattr(self.policy, 'lang_condition_model', None))
        if feedback and has_lang:
            kw['feedback'] = [feedback]

        return kw

    @staticmethod
    def obs_vec(obs_kwargs: dict[str, Any], encoded: torch.Tensor | None) -> torch.Tensor:
        if 'joint_state' in obs_kwargs:
            return obs_kwargs['joint_state'].detach().cpu().reshape(-1).float()
        return encoded.detach().cpu().mean(1).reshape(-1).float()

    def snapshot_steering(self):
        if not self.is_flow_dagger:
            return
        state = {
            k: v.detach().cpu().clone()
            for k, v in self.policy.decoder_wrapper.steering_net.state_dict().items()
        }
        self._steering_history.append(state)

    def revert_steering(self) -> bool:
        if not self.can_revert:
            return False
        prev = self._steering_history.pop()
        steering = self.policy.decoder_wrapper.steering_net
        steering.load_state_dict({k: v.to(self.device) for k, v in prev.items()})
        steering.eval()
        return True

    @torch.no_grad()
    def sample(self, obs_kwargs: dict[str, Any], *, use_steering: bool = False):
        if not exists(self.policy):
            acts = np.repeat(self.adapter.neutral_action[None], self.adapter.action_chunk_len, axis = 0)
            return acts, None, None, None

        self.policy.eval()
        enc, mask = self.policy.encode(**obs_kwargs)

        if isinstance(self.policy.decoder_wrapper, FlowActionDecoder):
            raw, noise = self.policy.decoder_wrapper.sample(
                enc,
                mask,
                steps = self.flow_steps,
                return_noise = True,
                use_steering = use_steering,
            )
        else:
            raw, noise = self.policy.decoder_wrapper.sample(enc, mask), None

        acts = self.policy._from_decoder_actions(raw)[0].cpu().numpy().astype(np.float32)
        if self.adapter.is_discrete:
            acts = np.asarray([self.adapter.encode_action(a) for a in acts], dtype = np.float32)

        return acts, noise, enc, mask

    @torch.no_grad()
    def steered_from_encoded(self, encoded: torch.Tensor | None, mask: torch.Tensor | None) -> np.ndarray | None:
        if not self.is_flow_dagger or not exists(encoded):
            return None
        self.policy.eval()
        raw = self.policy.decoder_wrapper.sample(encoded, mask, steps = self.flow_steps, use_steering = True)
        return self.policy._from_decoder_actions(raw)[0].cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def invert_actions(self, actions: np.ndarray, encoded: torch.Tensor | None, mask: torch.Tensor | None):
        """Invert action chunk a* -> noise latent w* via reverse ODE + optional local refinement."""
        actions = np.asarray([self.adapter.encode_action(a) for a in actions], dtype = np.float32)
        if not self.is_flow_dagger or not exists(encoded):
            return actions, None, None, None, None

        self.policy.eval()
        w_star, recon = self.policy.action_to_noise_latents(
            torch.from_numpy(actions)[None].to(self.device),
            steps = self.flow_steps,
            reverse_fixed_point_steps = self.reverse_fixed_point_steps,
            refine_steps = self.refine_steps,
            prior_weight = self.prior_weight,
            return_recon = True,
            encoded = encoded,
            mask = mask,
        )
        recon_np = recon[0].cpu().numpy().astype(np.float32)
        mse = float(np.mean((recon_np - actions) ** 2))
        norm = float(w_star.norm().item())
        return actions, w_star.detach(), recon_np, mse, norm

    @torch.no_grad()
    def batch_invert_chunks(self, obs_list: list[dict[str, Any]], chunk_arrs: list[np.ndarray]):
        """Vectorized batch encode, reverse ODE + local latent refinement, and base-action baseline."""
        num_chunks = len(chunk_arrs)
        if not self.is_flow_dagger or num_chunks == 0:
            return None, None, None, None, None

        self.policy.eval()
        enc_kw: dict[str, Any] = {
            'joint_state': torch.cat([kw['joint_state'] for kw in obs_list], dim = 0)
        }
        if 'video' in obs_list[0]:
            enc_kw['video'] = torch.cat([kw['video'] for kw in obs_list], dim = 0)
        else:
            enc_kw['state_tokens'] = torch.zeros(num_chunks, 1, self.policy.dim, device = self.device)

        if any('feedback' in kw for kw in obs_list):
            enc_kw['feedback'] = [kw['feedback'][0] if 'feedback' in kw else '' for kw in obs_list]

        enc_b, mask_b = self.policy.encode(**enc_kw)
        act_b = torch.from_numpy(np.asarray(chunk_arrs, dtype = np.float32)).to(self.device)

        w_b, recon_b = self.policy.action_to_noise_latents(
            act_b,
            steps = self.flow_steps,
            reverse_fixed_point_steps = self.reverse_fixed_point_steps,
            refine_steps = self.refine_steps,
            prior_weight = self.prior_weight,
            return_recon = True,
            encoded = enc_b,
            mask = mask_b,
        )
        base_raw = self.policy.decoder_wrapper.sample(enc_b, mask_b, steps = self.flow_steps, use_steering = False)
        base_b = self.policy._from_decoder_actions(base_raw).cpu().numpy().astype(np.float32)
        recon_np = recon_b.cpu().numpy().astype(np.float32)
        return enc_b, mask_b, w_b, recon_np, base_b

    def pretrain_base(
        self,
        *,
        num_demos: int = 8,
        steps: int = 250,
        batch_size: int = 16,
        lr: float = 1e-3,
        action_noise: float = 0.2,
        seed: int = 0,
    ):
        """Pretrain the frozen base Flow-ACT policy from `pretrain_fn` or `oracle_fn`."""
        env = self.adapter.env
        has_teacher = exists(self.adapter.pretrain_fn) or exists(self.adapter.oracle_fn)
        assert exists(self.policy) and exists(env) and has_teacher

        act_fn = self.adapter.pretrain_fn or (lambda e, o, rng: self.adapter.oracle_fn(e, o))
        rng = np.random.default_rng(seed)
        demos = []

        with self.adapter.headless():
            for ep in range(num_demos):
                obs, _ = env.reset(seed = seed + ep)
                states, acts = [], []

                for _ in range(400):
                    enc_a = self.adapter.encode_action(act_fn(env, obs, rng))
                    if action_noise > 0 and not self.adapter.is_discrete:
                        noise = rng.normal(0., action_noise, enc_a.shape).astype(np.float32)
                        enc_a = np.clip(enc_a + noise, self.adapter.action_low, self.adapter.action_high)

                    states.append(flat_obs(obs))
                    acts.append(enc_a)
                    obs, _, term, trunc, _ = env.step(self.adapter.decode_action(enc_a))
                    if term or trunc:
                        break

                if acts:
                    demos.append((np.asarray(states, dtype = np.float32), np.asarray(acts, dtype = np.float32)))

        base_params = [p for n, p in self.policy.named_parameters() if 'steering_net' not in n]
        opt = torch.optim.AdamW(base_params, lr = lr)
        self.policy.train()

        chunk_len = self.adapter.action_chunk_len
        for it in range(steps):
            js, ac = [], []
            for _ in range(batch_size):
                st, acts = demos[int(rng.integers(len(demos)))]
                s = int(rng.integers(len(acts)))
                js.append(st[s])
                ac.append(pad_chunk(acts[s:s + chunk_len], chunk_len))

            loss = self.policy(
                state_tokens = torch.zeros(batch_size, 1, self.policy.dim, device = self.device),
                joint_state = torch.from_numpy(np.asarray(js, dtype = np.float32)).to(self.device),
                actions = torch.from_numpy(np.asarray(ac, dtype = np.float32)).to(self.device),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

            if it % 50 == 0 or it == steps - 1:
                print(f'pretrain iter {it:4d} | loss {loss.item():.4f}')

        self.policy.eval()

    def _fit_critique_model(self, c_items: list[dict[str, Any]]):
        obs_dim = c_items[0]['obs_vec'].numel()
        act_dim = self.adapter.action_chunk_len * self.adapter.action_dim

        h_net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
            nn.Tanh(),
        ).to(self.device)

        pos_x, neg_x = [], []
        for v in c_items:
            feat = torch.cat((v['obs_vec'], v['actions'].reshape(-1)), dim = -1)
            (pos_x if v['score'] > 0 else neg_x).append(feat)

        for a in self.autonomous[-40:]:
            if 'obs_vec' in a:
                pos_x.append(torch.cat((a['obs_vec'], a['actions'].reshape(-1)), dim = -1))

        x_pos = torch.stack(pos_x, dim = 0).to(self.device) if pos_x else None
        x_neg = torch.stack(neg_x, dim = 0).to(self.device) if neg_x else None

        opt = torch.optim.AdamW(h_net.parameters(), lr = 5e-3, weight_decay = 3e-2)
        h_net.train()
        for _ in range(120):
            loss = torch.tensor(0., device = self.device)
            if exists(x_pos):
                loss = loss + F.mse_loss(h_net(x_pos), torch.ones(len(x_pos), 1, device = self.device))
            if exists(x_neg):
                loss = loss + F.mse_loss(h_net(x_neg), -torch.ones(len(x_neg), 1, device = self.device))
            opt.zero_grad()
            loss.backward()
            opt.step()

        h_net.eval()
        beta = min(1.8, 0.22 * min(len(pos_x), len(neg_x))) if (pos_x and neg_x) else 0.15
        return h_net, beta

    def _collect_critique_queries(self, c_items: list[dict[str, Any]], extra_states: list[tuple]):
        queries: list[list[Any]] = []
        seen: dict[bytes, int] = {}

        for v in c_items:
            sig = v['obs_vec'].numpy().round(3).tobytes()
            if sig not in seen:
                seen[sig] = len(queries)
                queries.append([v['obs_vec'], v['encoded'], v['mask'], [], []])
            queries[seen[sig]][3 if v['score'] > 0 else 4].append(v['actions'])

        for ov, enc, mask in extra_states:
            sig = ov.numpy().round(3).tobytes()
            if sig not in seen and len(queries) < 60:
                seen[sig] = len(queries)
                queries.append([ov, enc, mask, [], []])

        return queries

    def build_critique_targets(
        self,
        extra_states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
        num_candidates: int = 20,
    ):
        """KL-regularized TAMER/DSRL + FlowDAgger ODE inversion from Good (+1) / Bad (-1) critiques."""
        c_items = [v for v in self.critiques.values() if exists(v['encoded'])]
        if not c_items:
            return None, None, None

        h_net, beta = self._fit_critique_model(c_items)
        queries = self._collect_critique_queries(c_items, extra_states)

        B, K = len(queries), num_candidates
        obs_q = torch.stack([q[0] for q in queries], dim = 0).to(self.device)
        enc_q = torch.cat([q[1] for q in queries], dim = 0).to(self.device)
        has_mask = exists(queries[0][2])
        mask_q = torch.cat([q[2] for q in queries], dim = 0).to(self.device) if has_mask else None

        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(0)
            enc_rep = enc_q.repeat_interleave(K, dim = 0)
            mask_rep = mask_q.repeat_interleave(K, dim = 0) if has_mask else None
            raw, w_cand = self.policy.decoder_wrapper.sample(
                enc_rep,
                mask_rep,
                steps = self.flow_steps,
                return_noise = True,
                use_steering = False,
            )
            act_cand = self.policy._from_decoder_actions(raw)

            if self.adapter.is_discrete and self.adapter.action_chunk_len == 1:
                D = self.adapter.action_dim
                cands = act_cand[:, 0].argmax(-1).view(B, K)
                counts = torch.zeros(B, D, device = self.device)
                counts.scatter_add_(1, cands, torch.ones_like(cands, dtype = torch.float32))
                log_p_base = ((counts + 0.5) / (K + 0.5 * D)).log()

                eye = torch.full((D, D), -1.0, device = self.device)
                eye.fill_diagonal_(1.0)
                h_in = torch.cat((obs_q.repeat_interleave(D, dim = 0), eye.repeat(B, 1)), dim = -1)
                total = log_p_base + beta * h_net(h_in).view(B, D)

                for b, q in enumerate(queries):
                    for ga in q[3]:
                        total[b, int(ga.argmax())] += 3.5
                    for ba in q[4]:
                        total[b, int(ba.argmax())] -= 6.0

                a_star = eye[total.argmax(dim = 1)].unsqueeze(1)
                w_star = self.policy.action_to_noise_latents(
                    a_star,
                    steps = self.flow_steps,
                    reverse_fixed_point_steps = self.reverse_fixed_point_steps,
                    encoded = enc_q,
                    mask = mask_q,
                )
            else:
                h_in = torch.cat((obs_q.repeat_interleave(K, dim = 0), act_cand.reshape(B * K, -1)), dim = -1)
                scores = h_net(h_in).view(B, K) * max(beta, 0.5)
                act_bk = act_cand.view(B, K, self.adapter.action_chunk_len, self.adapter.action_dim)

                for b, q in enumerate(queries):
                    for ga in q[3]:
                        dist = ((act_bk[b] - ga.to(self.device)[None]) ** 2).mean(dim = (-1, -2))
                        scores[b] -= 2.0 * dist
                    for ba in q[4]:
                        same = ((act_bk[b] - ba.to(self.device)[None]) ** 2).mean(dim = (-1, -2)) < 0.08
                        scores[b, same] -= 4.0

                best_k = scores.argmax(dim = 1)
                w_star = w_cand.view(B, K, *w_cand.shape[1:])[torch.arange(B, device = self.device), best_k]

        return enc_q.detach().cpu(), (mask_q.detach().cpu() if has_mask else None), w_star.detach().cpu()

    def _steering_batch_loss(self, enc, mask, tgt, batch_size: int, rng) -> torch.Tensor:
        if len(enc) <= batch_size:
            return self.policy.steering_loss(
                encoded = enc,
                mask = mask,
                noise_targets = tgt,
                prior_weight = self.prior_weight,
            )
        idx = rng.integers(len(enc), size = batch_size)
        return self.policy.steering_loss(
            encoded = enc[idx],
            mask = mask[idx] if exists(mask) else None,
            noise_targets = tgt[idx],
            prior_weight = self.prior_weight,
        )

    def adapt(
        self,
        *,
        steps: int = 260,
        batch_size: int = 64,
        lr: float | None = None,
        extra_states: list[tuple] = (),
    ) -> list[float]:
        """Distill D_int (+ D_crit + D_auto) into `SteeringNetwork` with base weights frozen."""
        assert exists(self.policy), 'adaptation requires a `policy`'
        int_items = list(self.interventions.values())
        assert int_items or self.critiques, 'provide at least one correction or Good/Bad critique before adapting'

        self.snapshot_steering()
        rng = np.random.default_rng()
        losses: list[float] = []

        if self.is_flow_dagger:
            steering = self.policy.decoder_wrapper.steering_net
            opt = torch.optim.AdamW(steering.parameters(), lr = default(lr, self.lr), weight_decay = 1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))

            parts = []
            if int_items:
                parts.append(_cat_buffer(int_items, self.device))
            if self.critiques:
                ec, mc, tc = self.build_critique_targets(list(extra_states))
                if exists(ec):
                    parts.append((ec.to(self.device), mc.to(self.device) if exists(mc) else None, tc.to(self.device)))

            assert parts, 'no trainable steering targets produced'
            enc_i = torch.cat([p[0] for p in parts], dim = 0)
            tgt_i = torch.cat([p[2] for p in parts], dim = 0)
            mask_i = torch.cat([p[1] for p in parts], dim = 0) if all(exists(p[1]) for p in parts) else None

            has_auto = bool(self.autonomous) and bool(int_items)
            if has_auto:
                enc_a, mask_a, tgt_a = _cat_buffer(self.autonomous, self.device)

            steering.train()
            for _ in range(steps):
                loss = self._steering_batch_loss(enc_i, mask_i, tgt_i, batch_size, rng)
                if has_auto:
                    loss = 0.5 * loss + 0.5 * self._steering_batch_loss(enc_a, mask_a, tgt_a, batch_size, rng)

                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                losses.append(float(loss.item()))

            steering.eval()
        else:
            opt = torch.optim.AdamW(self.policy.parameters(), lr = default(lr, self.lr))
            self.policy.train()
            src = int_items or [v for v in self.critiques.values() if v['score'] > 0]
            assert src, 'non-flow policy requires action corrections or positive examples'

            for _ in range(steps):
                item = src[int(rng.integers(len(src)))]
                loss = self.policy(**item['obs_kwargs'], actions = item['actions'][None].to(self.device))
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))

            self.policy.eval()

        self.loss_history.extend(losses)
        return losses

    def save(self, path: str | Path | None = None) -> str:
        out_path = Path(default(path, self.save_path))
        fields = ('traj_id', 'chunk_idx', 'actions', 'noise_target', 'recon_mse', 'label')
        items = [{k: v[k] for k in fields} for v in self.interventions.values()]

        meta = {
            'title': self.adapter.title,
            'action_names': self.adapter.action_names,
            'num_autonomous': len(self.autonomous),
            'loss_history': self.loss_history,
        }

        if out_path.suffix == '.json':
            json_items = [
                {
                    **item,
                    'actions': item['actions'].tolist(),
                    'noise_target': item['noise_target'].tolist() if exists(item['noise_target']) else None,
                }
                for item in items
            ]
            out_path.write_text(json.dumps({**meta, 'interventions': json_items}, indent = 2))
        else:
            steering_sd = self.policy.decoder_wrapper.steering_net.state_dict() if self.is_flow_dagger else None
            torch.save({**meta, 'interventions': items, 'steering_state_dict': steering_sd}, out_path)

        return str(out_path.resolve())
