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

## Deformable Surgical Environments

Nim XPBD deformable surgical environments (compiled automatically on import via `nimporter-plus`) live under `SRT_H/envs/`:

- `SRT_H.envs.cholecystectomy` (default): deformable liver bed & gallbladder, Calot's triangle fascia dissection, titanium clipping, vessel division with arterial hemorrhage / bile-leak & CBD safety physics
- `SRT_H.envs.suturing`: Cosserat rod suture, curved-needle two-lip Neo-Hookean piercing, Capstan friction, and topological knot verification

```python
from SRT_H.envs import make_env

env = make_env('cholecystectomy')  # or 'suturing'
```

<img src="./assets/cholecystectomy_srt.png" width="720px"></img>

<img src="./assets/cholecystectomy_safety.png" width="720px"></img>

<img src="./assets/suturing_knot_srt.png" width="720px"></img>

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
