# JointFuseNet

JointFuseNet uses a seismic image and a coarse resistivity model to estimate 3D seismic velocity and electrical resistivity ahead of a tunnel face. This repository provides single-case inference with the two-block axial multi-attention model. The manuscript describes a four-block configuration. The ten paired examples are cases 0–9 from the prepared synthetic test split.

## Usage

### 1. Set up the environment

From the repository root, create a Python 3.12 environment:

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Install the dependencies:

```sh
python -m pip install -r requirements.txt
```

### 2. Download the weights

Download [jointfusenet-se-maxpool.pt from release v1.0.0](https://github.com/LKY-Nobug/JointFuseNet/releases/download/v1.0.0/jointfusenet-se-maxpool.pt). Create a folder named `checkpoints` in the repository root and save the file as `checkpoints/jointfusenet-se-maxpool.pt`.

SHA-256: `93df7fb7a0601545ac81f0c0a06939b16e6a166400bc45a45b663b5dfed6dd06`.

### 3. Run one example

```sh
python infer.py --input examples/data0.mat --target examples/model0.mat --output results/predictions.mat
```

The command runs on the CPU. The input contains normalized seismic and electrical channels. The script reads the normalization statistics from `examples/mean_std.json`. The optional target contains the reference velocity and resistivity for the same case. To use another example, replace both occurrences of 0 with the same case ID from 1 to 9.

### 4. Inspect the output

The script writes the predictions to `results/predictions.mat` in MATLAB MAT-file format. The file contains two 3D arrays. The second axis of each array follows the tunnel.

| Variable | Output | Shape | Unit |
| --- | --- | --- | --- |
| `velocity_m_s` | Seismic velocity | (30, 120, 30) | m/s |
| `resistivity_ohm_m` | Electrical resistivity | (30, 30, 30) | Ω·m |

## Contact

Corresponding author: Benchao Liu ([sduliubenchao@163.com](mailto:sduliubenchao@163.com)).

## License

The [MIT License](LICENSE) applies to the source code only. The synthetic examples and pretrained weights are outside its scope.
