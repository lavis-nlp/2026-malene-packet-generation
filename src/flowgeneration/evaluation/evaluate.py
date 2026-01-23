from typing import Any, List, TypeAlias
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import json
from collections import Counter


from flowgeneration.core.flow_labels import FlowLabel
from flowgeneration.data.converters import pcap_to_df
from flowgeneration.evaluation.classification.random_forest import RandomForestEvaluator
from flowgeneration.evaluation.domain_knowledge.domain_knowledge import DomainKnowledgeTest
from flowgeneration.flow_summary.flow_summary import FlowSummary, create_flow_summaries_direct

# Possible Types:
# - Dataframe with Filenames
# Filenames could be for csv or pcap
# - List with Filenames
# - List with Dataframes (flows in csv)
# - List with bytes (flows in pcap bytes)
EvaluableFlows: TypeAlias = pd.DataFrame | List[str] | List[pd.DataFrame] | List[bytes]

# Possible Types:
# - List with:
#   - int (FlowLabel number)
#   - str (FlowLabel string)
#   - List with: (for multilabel)
#       - int (FlowLabel number)
#       - str (FlowLabel string)
FlowLabels: TypeAlias = List[int] | List[str] | List[List[int]] | List[List[str]]

def evaluate_all_from_metadata(metadata: pd.DataFrame | str, split: float = 0.2, stratify: bool=True, verbose: bool=True, random_state=42) -> dict[str,Any]:
    """
    Evaluate generated flows against original flows based on metadata.
    Args:
        metadata (pd.DataFrame | str): Metadata DataFrame or path to CSV file containing:
            - generated_flow_path: Path to generated flow files.
            - original_flow_path: Path to original flow files.
            - label: Corresponding labels for each flow file.
        split (float): Proportion of data to use for testing (default is 0.2).
        stratify (bool): Whether to stratify the train-test split based on labels (default is False). This will remove all samples, where only one sample exists for a label.
    Returns:
        dict[str, Any]: Dictionary containing evaluation results for generated and real flows.
    """
    if isinstance(metadata, str):
        metadata = pd.read_csv(metadata)

    len_data = len(metadata)

    generated_data = metadata["generated_flow_path"].tolist()
    validation_data = metadata["original_flow_path"].tolist()
    labels = metadata["label"].tolist()

    if stratify:
        generated_data, validation_data, labels = remove_singleton_labels(
            generated_data, validation_data, labels
        )
        len_data = len(labels)

    idx_train, idx_test = train_test_split(
        list(range(len_data)), test_size=split, random_state=random_state, stratify=labels if stratify else None
    )
    generated_data_train = [generated_data[i] for i in idx_train]
    validation_data_train = [validation_data[i] for i in idx_train]

    validation_data_test = [validation_data[i] for i in idx_test]

    labels_train = [labels[i] for i in idx_train]
    labels_test = [labels[i] for i in idx_test]

    result = {}
    result["generated"] = evaluate_all(
        generated_data=generated_data_train,
        generated_labels=labels_train,
        validation_data=validation_data_test,
        validation_labels=labels_test,
        verbose=verbose,
        random_state=random_state,
    )

    result["real"] = evaluate_all(
        generated_data=validation_data_train,
        generated_labels=labels_train,
        validation_data=validation_data_test,
        validation_labels=labels_test,
        verbose=verbose,
        random_state=random_state,
    )
    return result

def remove_singleton_labels(generated_data, validation_data, labels):
    label_counts = Counter(labels)

    valid_indices = [
        i for i, lbl in enumerate(labels)
        if label_counts[lbl] > 1
    ]
    generated_filtered = [generated_data[i] for i in valid_indices]
    validation_filtered = [validation_data[i] for i in valid_indices]
    labels_filtered = [labels[i] for i in valid_indices]

    return generated_filtered, validation_filtered, labels_filtered

def evaluate_all(
    generated_data: EvaluableFlows,
    generated_labels: FlowLabels,
    validation_data: EvaluableFlows,
    validation_labels: FlowLabels,
    verbose: bool=True,
    random_state: int = 42,
) -> dict[str,Any]:
    # Step 1: Bring all Flows to List of dataframes and lables to list of int
    generated_data = _normalize_flows(generated_data, verbose=verbose)
    validation_data = _normalize_flows(validation_data, verbose=verbose)

    generated_labels = _normalize_labels(generated_labels)
    validation_labels = _normalize_labels(validation_labels)

    # Filter None (Also remove labels accordingly)
    generated_data, generated_labels = _filter_none_flows(generated_data, generated_labels)
    validation_data, validation_labels = _filter_none_flows(validation_data, validation_labels)

    # Step 2: Call evaluation function
    result_analyze = _analyze_data(generated_data)
    if verbose:
        print("Domain Knowledge Analysis Results:")
        print(json.dumps(result_analyze, indent=4))

    result_generation = _evaluate_generation(
            generated_data=generated_data,
            generated_labels=generated_labels,
            validation_data=validation_data,
            validation_labels=validation_labels,
            verbose=verbose,
            random_state=random_state,
        )
    if verbose:
        print("Generation Evaluation Results:")
        print(json.dumps(result_generation, indent=4))

    result = {
        "domain_knowledge": result_analyze,
        "generation_evaluation": result_generation,
    }

    return result


def evaluate_generation(
    generated_data: EvaluableFlows,
    generated_labels: FlowLabels,
    validation_data: EvaluableFlows,
    validation_labels: FlowLabels,
) -> dict[str, Any]:
    # Step 1: Bring all Flows to List of dataframes and lables to list of int
    generated_data = _normalize_flows(generated_data)
    validation_data = _normalize_flows(validation_data)

    generated_labels = _normalize_labels(generated_labels)
    validation_labels = _normalize_labels(validation_labels)

    # Step 2: Call evaluation function
    result = evaluate_generation(
        generated_data=generated_data,
        generated_labels=generated_labels,
        validation_data=validation_data,
        validation_labels=validation_labels,
    )

    return result


def analyze_data(data: EvaluableFlows) -> dict[str, Any]:
    # Step 1: Bring all Flows to List of dataframes
    data = _normalize_flows(data)

    # filter None
    data = [flow for flow in data if flow is not None]

    # Step 2: Call evaluation function
    result = _analyze_data(data)

    return result


def _normalize_flows(data: EvaluableFlows, verbose: bool = True) -> List[FlowSummary]:
    # Covert to list if it is a dataframe
    if isinstance(data, pd.DataFrame):
        data = data["file_path"].tolist()

    assert isinstance(
        data, list
    ), f"Unsupported type for data: {type(data)}. Should be list by now."
    assert len(data) > 0, "Data is empty"

    # Just assume that every item in data has the same type
    if isinstance(data[0], str):  # str should be filenames here (either csv or pcap)
        if data[0].endswith(".csv"):
            # Read everything in with pandas
            data = [pd.read_csv(filename) for filename in data]
        elif data[0].endswith(".pcap"):
            # Read in everything as bytes for later processing
            iter = tqdm(data, desc="Reading pcaps") if verbose else data
            data = [open(filename, "rb").read() for filename in iter]
        else:
            raise ValueError(f"Unsupported file type: {data[0]}")

    # Convert pcaps to dfs
    if isinstance(data[0], bytes):
        iter = tqdm(data, desc="Converting pcaps to dataframes") if verbose else data
        data = [pcap_to_df(pcap_bytes) for pcap_bytes in iter]

    assert all(isinstance(item, pd.DataFrame) for item in data)

    result = create_flow_summaries_direct(data, verbose=verbose)

    return result


def _normalize_labels(labels: FlowLabels) -> List[List[int]]:
    normalized = []
    for labels_item in labels:
        converted = []

        # Ensure all lists are nested lists
        if type(labels_item) is not list:
            labels_item = [labels_item]

        for label in labels_item:
            if isinstance(label, FlowLabel):
                # already a FlowLabel
                converted.append(label.value)
            elif isinstance(label, int):
                # convert from integer value
                converted.append(label)
            elif isinstance(label, str):
                # convert from string name
                enum_val = FlowLabel.from_str(label)
                if enum_val is not None:
                    converted.append(enum_val.value)
                else:
                    print(f"Unknown label string: {label}. Adding -1 instead.")
                    converted.append(-1)

            else:
                raise TypeError(f"Unsupported label type: {type(label)}")
        normalized.append(converted)
    return normalized

def _filter_none_flows(
    data: List[FlowSummary],
    labels: List[List[int]],
) -> tuple[List[FlowSummary], List[List[int]]]:
    filtered_data = []
    filtered_labels = []

    for flow, label in zip(data, labels):
        if flow is not None:
            filtered_data.append(flow)
            filtered_labels.append(label)

    return filtered_data, filtered_labels


def _analyze_data(data: List[FlowSummary]) -> dict[str, object]:
    domain_knowledge_evaluator = DomainKnowledgeTest()

    result = domain_knowledge_evaluator.eval(data)

    return result


def _evaluate_generation(
    generated_data: List[FlowSummary],
    generated_labels: List[List[int]],
    validation_data: List[FlowSummary],
    validation_labels: List[List[int]],
    verbose: bool = True,
    random_state: int = 42,
) -> dict[str, object]:
    result = dict()

    random_forest_evaluator = RandomForestEvaluator()

    results_rf = random_forest_evaluator.eval(
        X_train=generated_data,
        y_train=generated_labels,
        X_test=validation_data,
        y_test=validation_labels,
        verbose=verbose,
        random_state=random_state,
    )
    results_rf.pop("per_class", None)
    result.update(results_rf)

    return result

