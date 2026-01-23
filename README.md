# 2026-malene-packet-generation

## Discrimination Tests
All discrimination tests can be found in the `discrimination_tests` folder.

## Installation

1. Create a new Python virtual environment or Conda environment.
2. Install PyTorch (see the official PyTorch Get Started page to choose the correct version for your system).
3. Install the project and its dependencies:

```bash
pip install -e .
```

## Flow Generation

### Requirements
You need the following inputs:
- A directory containing pcap files
- A CSV file containing flow labels with the following columns:
    - flow_pcap: path to the corresponding pcap file
    - label_idxs: array of numeric label indices (e.g. [0])
    - label_names: array of label names (e.g. ["tcp_data"])

### Preprocess Files

```bash
python flowgeneration/data/process_pcap.py
```

### Create Index File

Use the script `scripts/create_index_file.py` to generate an index file for a directory of flow files.

Arguments:
- base_dir_path: path to the directory containing flow files
- flow_label_file_path: path to the CSV file with flow labels
- output_file_path: path where the index file will be written

Example usage:

```bash
python scripts/create_index_file.py \
    /path/to/flows \
    /path/to/flow_labels.csv \
    /path/to/output_index.csv
```

### Bayesian Network

#### Training

Train the Bayesian Network model using the index file created in the previous step.

Arguments:
- --index_file: path to the index file (required)
- --model_save_path: path to save the trained model
- --limit_data: optionally limit the number of flows for quick testing

Example usage:

```bash
python src/flowgeneration/generation/bayesian_network/train.py \
    --index_file /path/to/index_file.json \
    --model_save_path bayesian_network_flow_model.pkl
```

#### Generation

Generate new network flows using a trained Bayesian Network model.

Arguments:
- --model_path: path to the trained model
- --index_file: path to the index file (required)
- --save_root: directory where generated flows and metadata will be saved (required)
- --num_samples: number of flows to generate

Example usage:

```bash
python src/flowgeneration/generation/bayesian_network/generate.py \
    --model_path bayesian_network_flow_model.pkl \
    --index_file /path/to/index_file.json \
    --save_root /path/to/output_dir \
    --num_samples 100
```

### NetSSM

#### Training

Train a NetSSM model using the generated index file.

Arguments:
- --index_file: path to the index file (required)
- --save_dir: directory where trained models will be saved

Example usage:

```bash
python src/flowgeneration/generation/net_ssm/train.py \
    --index_file /path/to/index_file.json \
    --save_dir /path/to/model_dir
```

#### Generation
Generate new flows using a trained NetSSM model.

Arguments:
- --index_file: path to the index file (required)
- --save_root: directory to save generated flows and metadata (required)
- --model_path: path to the trained model file (required)
- --num_samples: number of flows to generate

Example usage:

```bash
python src/flowgeneration/generation/net_ssm/generate.py \
    --index_file /path/to/index_file.json \
    --model_path /path/to/model.pt \
    --save_root /path/to/output_dir \
    --num_samples 100
```

### Evaluation

Evaluate the quality of generated pcap files compared to real pcap files.

Arguments:
- --metadata_file: path to a CSV file containing paths to generated and real pcap files (required)
- --save_path: path to save evaluation results as a JSON file
- --limit_data: optionally limit the number of samples for quick testing

Example usage:

```bash
python scripts/evaluate_dirs.py \
    --metadata_file /path/to/metadata.csv \
    --save_path evaluation_results.json
```

