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

## Surgical Simulator

Headless [Nim](https://nim-lang.org/install.html) XPBD deformable surgical environments (compiled on import via `nimporter-plus`) with a native zero-GPU Z-buffered endoscopic renderer (rest-pose procedural biological textures, analytic bump mapping, subsurface scattering, PBR surgical steel, braided suture, metric `float32` depth, and 16-class semantic segmentation) for end-to-end testing of the hierarchical SRT-H policy.

Three bimanual surgical environments are included:
- `cholecystectomy` — gallbladder retraction, hepatocystic dissection, cystic duct/artery clipping & division, CBD safety
- `appendectomy` — mesoappendix dissection, RF electrocautery with thermal blanching & smoke plumes, Endoloop ligation, translucent Endobag specimen extraction
- `suturing` — Cosserat suture thread with Capstan friction, bimanual instrument knot tying, curved needle driving & wound closure

```python
from SRT_H.envs import make_env

# Privileged state mode (default)
env = make_env('cholecystectomy') # also 'appendectomy', 'suturing'

# Non-privileged visuomotor mode: 4-view RGB (stereo endoscope + L/R wrist cams) + proprioception + 18-D F/T
vis_env = make_env(
    'cholecystectomy',
    obs_mode = 'pixels',
    obs_image_size = (64, 64),
    include_depth = True,
    include_seg = True,
)
obs, info = vis_env.reset(seed = 0)
# obs['images']: (4, 64, 64, 3) uint8, obs['depth']: (4, 64, 64) float32, obs['segmentation']: (4, 64, 64) uint8
```

End-to-end visuomotor SRT-H evaluation:

```bash
$ python -m SRT_H.envs.cholecystectomy.eval_srt --obs_mode pixels --image_size 224
```

<a href="./assets/cholecystectomy.mp4"><img src="./assets/cholecystectomy.webp" width="420px"></img></a>
<a href="./assets/appendectomy.mp4"><img src="./assets/appendectomy.webp" width="420px"></img></a>
<a href="./assets/suturing.mp4"><img src="./assets/suturing.webp" width="420px"></img></a>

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
