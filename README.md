# HiDyC-Det | VisDrone reference implementation

Applied Sciences · applsci-4692508 · VisDrone2019-DET

## Where to find the model parser

- [Modified tasks.py](ultralytics/nn/tasks.py) integrates C3k2_PHCA, BDCF and Detect_DSC_Head directly in parse_model for Ultralytics 8.3.9.
- Keep PHCA.py, BDCF.py and DSCHead.py beside tasks.py.
- [Full model](configs/yolo11n-full.yaml) and [ablation configurations](configs/) use this parser. Run the scripts from this directory in a fresh virtual environment. If another ultralytics checkout is on PYTHONPATH, remove that entry first.

## What is included

The three Python modules contain the active custom layers extracted from the revised detector. This reference implementation isolates the components used in the paper. The supplementary results PDF contains the reported test-dev scores for all 45 runs, including the three baseline configurations without custom modules.

| Source     | Entry point     | Implementation                                               |
| ---------- | --------------- | ------------------------------------------------------------ |
| PHCA.py    | C3k2_PHCA       | Stages 0–3, directional branches, attention and fusion, with the branch controls in Table 4 |
| BDCF.py    | BDCF            | Two-way compensation with a sequential or parallel reverse update |
| DSCHead.py | Detect_DSC_Head | Shared prediction core, level-specific biases, per-side statistics and additive logit adjustment |

The PHCA wrappers and BDCF helpers come from the original block module. The BDCF switch incorporates the parallel change from the training launcher. DSCHeadLQE implements the corrected score path. The head inherits the public Detect interface to support stride initialization and device changes. The shared prediction layers are defined in DSCHead.py.

SquareTrainer keeps validation batches square. Run from this folder outside any other Ultralytics checkout. Use one device per process.

## Configurations

Use each identifier below as the second argument of run.py. Its file is configs/yolo11n-IDENTIFIER.yaml.

| Table   | Identifiers                                                  | Prediction levels          |
| ------- | ------------------------------------------------------------ | -------------------------- |
| 1 and 2 | full                                                         | P2–P5                      |
| 2       | no-phca, no-bdcf, no-dsc                                     | P2–P5, one module replaced |
| 3       | sequential, parallel                                         | P3–P5, four fusion nodes   |
| 4       | phca-full, phca-no-dga, phca-no-lpa, phca-no-rdcm, phca-no-sagm, phca-no-sabf | P3–P5                      |

The no-dsc configuration replaces the entire head. The phca-full configuration tests intact PHCA in a three-level model. The parallel setting uses the original refined target for both the reverse gate and reverse transfer. The no-SABF setting concatenates the branch outputs.
