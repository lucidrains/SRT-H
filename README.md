<img src="./fig2.png" width="450px"></img>

## SRT-H (wip)

Implementation of the model architecture for [SRT-H](https://h-surgical-robot-transformer.github.io/) out of Stanford / Johns Hopkins

## FlowDAgger UI

```bash
$ srt-dagger
```

Or with any Gymnasium environment:

```bash
$ srt-dagger --env LunarLanderContinuous-v3
```

## Appreciation

- [Pranoy](https://github.com/pranoyr) for catching an issue with the L1 loss weighting for the task loss!

## Mock Surgical Simulator

Toy [Nim](https://nim-lang.org/install.html) mockup environments (`cholecystectomy`, `appendectomy`, `inguinal_hernia`, `ventral_hernia`, `suturing`) with a simple CPU multi-view renderer, solely for end-to-end sanity testing of the hierarchical SRT-H policy.

```python
from SRT_H.envs import make_env

env = make_env(
    'cholecystectomy',               # also 'appendectomy', 'inguinal_hernia', 'ventral_hernia', 'suturing'
    obs_mode = 'pixels',
    obs_image_size = (64, 64),
    arm_config = 'dvrk',             # 7-DoF PSM + EndoWrist + cannula wrist cams & endoscopic optics
    appearance_config = 'randomized',# textbook | clinical | randomized (opaque Calot/meso fat sheath + Lund's node + DR)
    physiology_config = 'living',    # off | gentle | living | living_hard (respiration + perfused-artery pulsation)
    ecm_config = 'dvrk',             # fixed | dvrk | dvrk_hard (4-DoF stereo ECM pose/roll/zoom + drift)
    action_frame = 'camera',         # world | camera | ee (ECM-invariant camera-frame actions & proprioception)
    anatomy_variant = 'random',      # chole: classic | low_parallel_duct | caterpillar_artery; append: classic | retrocecal | pelvic
)
obs, info = env.reset(seed = 0)
```

Example state-to-vision DAgger distillation runs:

```bash
$ python -m SRT_H.envs.cholecystectomy.eval_srt --obs_mode pixels --image_size 224 --distill_from_state --device auto
$ python -m SRT_H.envs.appendectomy.eval_srt --obs_mode pixels --image_size 224 --distill_from_state --device auto
$ python -m SRT_H.envs.inguinal_hernia.eval_srt --obs_mode pixels --image_size 224 --distill_from_state --device auto
$ python -m SRT_H.envs.ventral_hernia.eval_srt --obs_mode pixels --image_size 224 --distill_from_state --device auto
```

<a href="./assets/cholecystectomy.mp4"><img src="./assets/cholecystectomy.webp" width="420px"></img></a>
<a href="./assets/appendectomy.mp4"><img src="./assets/appendectomy.webp" width="420px"></img></a>
<a href="./assets/inguinal_hernia.mp4"><img src="./assets/inguinal_hernia.webp" width="420px"></img></a>
<a href="./assets/ventral_hernia.mp4"><img src="./assets/ventral_hernia.webp" width="420px"></img></a>
<a href="./assets/suturing.mp4"><img src="./assets/suturing.webp" width="420px"></img></a>

### Anatomical Variations & Viscoelastic Cobweb Fascia

<img src="./assets/chole_anatomical_variants.png" width="845px"></img>
<img src="./assets/append_anatomical_variants.png" width="845px"></img>
<img src="./assets/cobweb_fascia_showcase.png" width="845px"></img>

### Clinical Appearance DR, Opaque Fat Dissection, Dynamic ECM & Living Physiology

<img src="./assets/sim2real_clinical_showcase.png" width="845px"></img>
<a href="./assets/living_physiology_demo.mp4"><img src="./assets/living_physiology_demo.webp" width="845px"></img></a>

## Sparse-Reward Suturing (SGS + MuJoCo Warp)

True bimanual dVRK curved-needle pickup, two-hole wound-lip threading (`5.2 -> 3.6 -> 2.4 mm`), left-forceps distal handoff, and curved pull-through extraction on deformable porcine dermis learned from 100% pure binary sparse reward via Success-Guided Sampling ([`env-ssl-wrapper`](https://github.com/lucidrains/env-ssl-wrapper)), [`x-ppo`](https://github.com/lucidrains/x-ppo), and [`mujoco_warp_lucidrains_fork`](https://github.com/lucidrains/mujoco_warp).

```bash
# Train hierarchical skills + online skill-chaining at tightest 2.4 mm holes (pure {0, 1} sparse reward)
$ python train_suture_sgs.py --task thread --updates 420 --native-polish 80 --save-ckpt ckpts/drive.pt
$ python train_suture_sgs.py --task handoff --updates 240 --native-polish 60 --save-ckpt ckpts/handoff.pt
$ python train_suture_sgs.py --task handoff --hole-schedule 0.0024 --load-ckpt ckpts/handoff.pt --chain-from-drive ckpts/drive.pt --updates 150 --lr 2e-4 --save-ckpt ckpts/handoff_chained.pt
$ python train_suture_sgs.py --eval-hierarchical --drive-ckpt ckpts/drive.pt --handoff-ckpt ckpts/handoff_chained.pt --hole-schedule 0.0024 --video-out assets/suture_sgs.mp4 --webp-out assets/suture_sgs.webp
```

<a href="./assets/suture_sgs.mp4"><img src="./assets/suture_sgs.webp" width="640px"></img></a>

### Hierarchical Knot Tying (Atomic SGS Tiers & E2E Learned Skill Composition)

Pure Metal GPU XPBD suture rod physics ([`suture_warp/knot_physics.py`](./suture_warp/knot_physics.py)) paired with an exact multi-view Alexander Laurent polynomial $\Delta(t)$ + writhe topological verifier ([`suture_warp/topology.py`](./suture_warp/topology.py)) and **zero knot-specific inductive bias or scripted robot motions**:

- **Tier 1 (Uniform 14-DoF Knot-Agnostic Atomic Skills + Rail-Free Porcine Dermal Stitching, 100% pure `{0, 1}` binary SGS)**:
  - Uniform 104-dim physical + generic goal-command observation (zero verifier leaks) and uniform full 14-DoF bimanual action space across every skill (`grasp_reach`: `100.0%`, barrel-steady `wind`: `100.0%`, `thread_through`: `100.0%`, unlocked-jaw `tension_lock`: `95.0%`), with exact bilateral `x -> -x` mirror symmetry.
  - `skin_stitch`: 14-DoF rigid curved CT-1 needle & braided suture threading through both 2.4 mm porcine dermal holes with 33-point zero-gap bridge collision & analytical jaw-skin clearance (zero circular rails, zero orientation snaps) — **`79.2%` (`19/24` held-out DR at `w = 1.00`, `100.0%` zero tunneling)**.
- **Tier 2 (End-to-End Learned Hierarchical Skill Composer, [`suture_warp/knot_composer.py`](./suture_warp/knot_composer.py))**:
  - A neural Manager (`HierarchicalComposerPolicy`, `HI_OBS_DIM = 82`, `HI_GOAL_DIM = 9`) freely outputs `(skill_id, mirror_bit, goal_z)` over all frozen Tier-1 skills with zero precondition masks, zero goal overrides, and fixed `macro_k = 8` steps, trained end-to-end via SGS + `x-ppo` strictly from binary Alexander polynomial verification (+ real 2-hole porcine dermal bridge passage with zero pins for `skin_overhand`).

| Target (Audited Zero-Bias Retrain) | Verification | Cinch `w = 1.00` (`n = 24` DR) | Honest Post-Release Locked (`n = 24, w = 1.00`) | Zero Tunnel | Training Progression (`upd 1 -> mid -> final`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Pig-Skin Stitch** (rail-free) | 33-pt CT-1 needle + 2.4 mm dermal holes | **79.2%** (`19/24`) | **79.2%** (`in_skin = 79.2%`) | **100.0%** | `0% → 0% (upd 190) → 62.5% (upd 340) → 79.2%` |
| **Pig-Skin Overhand ($3_1$, 0 pins)** | $\Delta(t) = t^{-1}-1+t$ + dermal bridge | **91.7%** (`22/24`) | **62.5%** (`15/24`, dual-verified) | **100.0%** | `0% → 4.2% (upd 90) → 50.0% (upd 135) → 62.5%` |
| **Overhand ($3_1$)** | $\Delta(t) = t^{-1} - 1 + t$ ($\det=3$) | **100.0%** (`24/24`) | **95.8%** (`23/24`) | **100.0%** | `0% → 33.3% (upd 90) → 79.2% (upd 135) → 95.8%` |
| **Double Overhand ($5_1$)** | $\Delta(t) = t^{-2}-t^{-1}+1-t+t^2$ ($\det=5$) | 0.0% (`w0.50 = 100%`, `w0.75 = 8.3%`) | 0.0% (`w0.50 = 100%`) | 83.3% | Reached `f* = 0.76–0.90` in 180 upds; needs longer credit horizon |
| **Figure-Eight ($4_1$, 0-twist start)** | $\Delta(t) = -t^{-1} + 3 - t$ ($\det=5$) | 0.0% (`w0.50 = 45.8%`) | 0.0% (`w0.50 = 25.0%`) | 100.0% | Stalled at `f* = 0.53` (needs a free-bight twist primitive) |

```bash
# Tier 1: train uniform 14-DoF atomic skills & rail-free pig-skin stitching (pure {0, 1} SGS)
$ python train_knot_sgs.py --tier 1 --skill grasp_reach    --updates 160 --native-polish 30 --save-ckpt ckpts/knot/grasp_reach.pt    --save-stages-dir ckpts/knot/stages
$ python train_knot_sgs.py --tier 1 --skill wind           --updates 200 --native-polish 30 --save-ckpt ckpts/knot/wind.pt           --save-stages-dir ckpts/knot/stages
$ python train_knot_sgs.py --tier 1 --skill thread_through --updates 160 --native-polish 30 --save-ckpt ckpts/knot/thread_through.pt --save-stages-dir ckpts/knot/stages
$ python train_knot_sgs.py --tier 1 --skill tension_lock   --updates 140 --native-polish 30 --save-ckpt ckpts/knot/tension_lock.pt   --save-stages-dir ckpts/knot/stages
$ python train_knot_sgs.py --tier 1 --skill skin_stitch    --n-envs 96 --updates 320 --native-polish 60 --save-ckpt ckpts/knot/skin_stitch.pt --save-stages-dir ckpts/knot/stages

# Tier 2: learn zero-override, zero-mask hierarchical skill composition at fixed macro_k = 8
$ python train_knot_sgs.py --tier 2 --target skin_overhand   --n-envs 48 --hi-rollout-steps 16 --macro-k 8 --max-macro-steps 16 --lr 4e-4 --updates 140 --native-polish 40 --save-ckpt ckpts/knot/compose_skin_overhand.pt --save-stages-dir ckpts/knot/stages
$ python train_knot_sgs.py --tier 2 --target overhand        --n-envs 48 --hi-rollout-steps 16 --macro-k 8 --max-macro-steps 16 --lr 4e-4 --updates 140 --native-polish 40 --save-ckpt ckpts/knot/compose_overhand.pt --save-stages-dir ckpts/knot/stages
$ python train_knot_sgs.py --tier 2 --target double_overhand --n-envs 48 --hi-rollout-steps 16 --macro-k 8 --max-macro-steps 18 --lr 4e-4 --updates 140 --native-polish 40 --save-ckpt ckpts/knot/compose_double_overhand.pt --save-stages-dir ckpts/knot/stages
$ python train_knot_sgs.py --tier 2 --target figure_eight    --n-envs 48 --hi-rollout-steps 16 --macro-k 8 --max-macro-steps 18 --lr 4e-4 --updates 140 --native-polish 40 --save-ckpt ckpts/knot/compose_figure_eight.pt --save-stages-dir ckpts/knot/stages
```

<a href="./assets/knot_sgs.mp4"><img src="./assets/knot_sgs.webp" width="640px"></img></a>

*Early → Mid → Final training progression on the same held-out DR seed (`2026`, zero cherry-picking): rail-free curved-needle pig-skin stitching (`0% → 79.2%`), zero-pin pig-skin overhand (`0% → 62.5%` post-release locked), and free-space overhand (`0% → 95.8%` post-release locked).*

## Citations

```bibtex
@misc{kim2025srthhierarchicalframeworkautonomous,
    title   = {SRT-H: A Hierarchical Framework for Autonomous Surgery via Language Conditioned Imitation Learning},
    author  = {Ji Woong Kim and Juo-Tung Chen and Pascal Hansen and Lucy X. Shi and Antony Goldenberg and Samuel Schmidgall and Paul Maria Scheikl and Anton Deguet and Brandon M. White and De Ru Tsai and Richard Cha and Jeffrey Jopling and Chelsea Finn and Axel Krieger},
    year    = {2025},
    eprint  = {2505.10251},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2505.10251},
}
```

```bibtex
@article{Kim2024SurgicalRT,
    title   = {Surgical Robot Transformer (SRT): Imitation Learning for Surgical Tasks},
    author  = {Ji Woong Kim and Tony Zhao and Samuel Schmidgall and Anton Deguet and Marin Kobilarov and Chelsea Finn and Axel Krieger},
    journal = {ArXiv},
    year    = {2024},
    volume  = {abs/2407.12998},
    url     = {https://api.semanticscholar.org/CorpusID:271270134}
}
```

```bibtex
@misc{zhao2023learningfinegrainedbimanualmanipulation,
    title   = {Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware},
    author  = {Tony Z. Zhao and Vikash Kumar and Sergey Levine and Chelsea Finn},
    year    = {2023},
    eprint  = {2304.13705},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2304.13705},
}
```

```bibtex
@misc{heng2025vitacformerlearningcrossmodalrepresentation,
    title   = {ViTacFormer: Learning Cross-Modal Representation for Visuo-Tactile Dexterous Manipulation},
    author  = {Liang Heng and Haoran Geng and Kaifeng Zhang and Pieter Abbeel and Jitendra Malik},
    year    = {2025},
    eprint  = {2506.15953},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2506.15953},
}
```

```bibtex
@misc{shi2024yellrobotimprovingonthefly,
    title   = {Yell At Your Robot: Improving On-the-Fly from Language Corrections},
    author  = {Lucy Xiaoyang Shi and Zheyuan Hu and Tony Z. Zhao and Archit Sharma and Karl Pertsch and Jianlan Luo and Sergey Levine and Chelsea Finn},
    year    = {2024},
    eprint  = {2403.12910},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2403.12910},
}
```

```bibtex
@misc{gladstone2026explorativemodelingunlockingpretraining,
    title   = {Explorative Modeling: Unlocking a Third Pretraining Axis and End-to-End Generation},
    author  = {Alexi Gladstone and Heng Ji and Yilun Du},
    year    = {2026},
    eprint  = {2607.27372},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2607.27372},
}
```

```bibtex
@inproceedings{murray2026flowdagger,
    title   = {{FlowDAgger}: Human-in-the-Loop Adaptation of Generative Robot Policies in Latent Space},
    author  = {Michael Murray and Daphne Chen and Simran Bagaria and Dean Fortier and Tess Hellebrekers and Galen Mullins and Harshavardhan Gajarla and Oier Mees and Maya Cakmak and Andrey Kolobov},
    booktitle = {Proceedings of the 10th Conference on Robot Learning},
    year    = {2026},
    url     = {https://arxiv.org/abs/2607.08877},
}
```

```bibtex
@misc{zhang2026alphanistemergentassemblyskills,
    title   = {AlphaNIST: Emergent Assembly Skills from Binary Task Rewards},
    author  = {Octi Zhang and Iretiayo Akinola and Rosario Scalise and Mateo Guaman Castro and Patrick Yin and Tobias Widmer and Miles Macklin and Chris Amevor and Dylan Turpin and Dirk Van Gelder and Jan Carius and Ankur Handa and Gavriel State and Yunrong Guo and Yashraj Narang},
    year    = {2026},
    eprint  = {2610.13354},
    archivePrefix = {arXiv},
    primaryClass = {cs.AI},
    url     = {https://arxiv.org/abs/2610.13354},
}
```

```bibtex
@misc{zhang2026balanceddatadietaddressing,
    title   = {A Balanced Data Diet: Addressing the Exploration Bottleneck in Mega-Scale RL for Robot Control},
    author  = {Octi Zhang and Mateo Guaman Castro and Patrick Yin and Ignacio Dagnino and Abhishek Gupta and Rosario Scalise and Byron Boots},
    year    = {2026},
    eprint  = {2610.12465},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2610.12465},
}
```
