from sklearn.ensemble import RandomForestClassifier
from sklearn import tree
from sklearn.metrics import classification_report
import time
import numpy as np

from flowgeneration.evaluation.evaluator_abcs import EvaluatorComparisonBased
from flowgeneration.flow_summary.flow_summary import FlowSummary
from flowgeneration.evaluation.classification.helpers import load_classification_data, process_classification_data_from_lists

class RandomForestEvaluator(EvaluatorComparisonBased):


    def eval(self, X_train, y_train, X_test, y_test, verbose: bool = True, random_state: int = 42) -> dict:
        # train are flow summary lists, y are lists of labels (int)

        if verbose:
            print(">>> Before preprocessing:")
            print(f"X_train type: {type(X_train)}, length: {len(X_train) if X_train is not None else 'None'}")
            print(f"y_train type: {type(y_train)}, length: {len(y_train) if y_train is not None else 'None'}")
            print(f"X_test  type: {type(X_test)}, length: {len(X_test) if X_test is not None else 'None'}")
            print(f"y_test  type: {type(y_test)}, length: {len(y_test) if y_test is not None else 'None'}")

        # Preprocess the data
        # print("Preprocessing data...")
        X_train, y_train, X_test, y_test = self.pre_process_data(X_train, y_train, X_test, y_test)
        # print("Preprocessing complete.")

        if verbose:
            print("\n>>> After preprocessing:")
            if hasattr(X_train, "shape"):
                print(f"X_train shape: {X_train.shape}, dtype: {getattr(X_train, 'dtype', 'N/A')}")
            else:
                print(f"X_train type: {type(X_train)}, sample: {X_train[:3] if X_train else 'empty'}")

            if hasattr(y_train, "shape"):
                print(f"y_train shape: {y_train.shape}, dtype: {getattr(y_train, 'dtype', 'N/A')}")
            else:
                print(f"y_train type: {type(y_train)}, sample: {y_train[:10] if y_train else 'empty'}")

            if hasattr(X_test, "shape"):
                print(f"X_test shape: {X_test.shape}, dtype: {getattr(X_test, 'dtype', 'N/A')}")
            else:
                print(f"X_test type: {type(X_test)}, sample: {X_test[:3] if X_test else 'empty'}")

            if hasattr(y_test, "shape"):
                print(f"y_test shape: {y_test.shape}, dtype: {getattr(y_test, 'dtype', 'N/A')}")
            else:
                print(f"y_test type: {type(y_test)}, sample: {y_test[:10] if y_test else 'empty'}")

        # Safety check before training
        if X_train is None or len(X_train) == 0:
            raise ValueError("X_train is empty or None after preprocessing.")
        if y_train is None or len(y_train) == 0:
            raise ValueError("y_train is empty or None after preprocessing.")


        # print("Training Random Forest classifier...")
        clf = RandomForestClassifier(random_state=random_state)
        clf.fit(X_train, y_train)

        # if verbose:
        # print(">>> Training complete.")

        prediction = clf.predict(X_test)

        report = compute_report(y_test, prediction)

        report = {
            "micro": {
                "precision": report["micro avg"]["precision"],
                "recall": report["micro avg"]["recall"],
                "f1-score": report["micro avg"]["f1-score"],
            },
            "macro": {
                "precision": report["macro avg"]["precision"],
                "recall": report["macro avg"]["recall"],
                "f1-score": report["macro avg"]["f1-score"],
            },
            "weighted": {
                "precision": report["weighted avg"]["precision"],
                "recall": report["weighted avg"]["recall"],
                "f1-score": report["weighted avg"]["f1-score"],
            },
            "samples": {
                "precision": report["samples avg"]["precision"],
                "recall": report["samples avg"]["recall"],
                "f1-score": report["samples avg"]["f1-score"],
            },
            "per_class": {k: v for k, v in report.items() if k.startswith("cls_") and v["support"] > 0},
        }

        return report

    def pre_process_data(self, X_train, y_train, X_test, y_test):
        return process_classification_data_from_lists(X_train, y_train, X_test, y_test)

def compute_report(target, preds):
    label_classes = [f"cls_{idx}" for idx in range(1, len(target[0]) + 1)]
    report: dict = classification_report(target, preds, zero_division=0, output_dict=True, target_names=label_classes)

    macros_for_non_zero = macro_for_non_empty(report=report, label_classes=set(label_classes))
    for key, value in macros_for_non_zero.items():
        report["macro avg"][key] = value

    return report

def macro_for_non_empty(report: dict, label_classes: set) -> dict:
    # get the scores for each class if their support is more than zero
    scores = {
        "precision": [],
        "recall": [],
        "f1-score": [],
    }

    for label in label_classes:
        support = report[label]["support"]
        if support == 0:
            continue

        scores["precision"].append(report[label]["precision"])
        scores["recall"].append(report[label]["recall"])
        scores["f1-score"].append(report[label]["f1-score"])

    # compute macro
    macro_precision = np.mean(scores["precision"]).item()
    macro_recall = np.mean(scores["recall"]).item()
    macro_f1 = np.mean(scores["f1-score"]).item()

    return {
        "precision": macro_precision,
        "recall": macro_recall,
        "f1-score": macro_f1,
    }


def train_rf(X_train, y_train, X_test, y_test):
    clf = RandomForestClassifier()
    clf.fit(X_train, y_train)

    prediction = clf.predict(X_test)

    report = compute_report(y_test, prediction)

    return report

def train_dt(X_train, y_train, X_test, y_test):
    start_time = time.time()
    print("Starting training...")
    clf = tree.DecisionTreeClassifier()
    clf.fit(X_train, y_train)
    print("Training complete, starting prediction...")
    print('Elapsed time:', time.time() - start_time)

    prediction = clf.predict(X_test)

    report = classification_report(y_test, prediction, zero_division=0)
    print("Prediction complete, printing report.")
    print('Elapsed time:', time.time() - start_time)
    print(report)


if __name__ == "__main__":
    # Real data
    X_train, y_train, X_test, y_test = load_classification_data("flowvisualization/pickeled_files/classifier_data/real_data")
    X_train = X_train.to_numpy()
    X_test = X_test.to_numpy()

    print("-"*100)
    print("Decision Tree on real data")
    train_dt(X_train, y_train, X_test, y_test)

    print("-"*100)
    print("Random forest on real data")
    train_rf(X_train, y_train, X_test, y_test)

    # Generated data
    X_train, y_train, X_test, y_test = load_classification_data("flowvisualization/pickeled_files/classifier_data/generated_data")
    X_train = X_train.to_numpy()
    X_test = X_test.to_numpy()

    print("-"*100)
    print("Decision Tree on generated data")
    train_dt(X_train, y_train, X_test, y_test)

    print("-"*100)
    print("Random forest on generated data")
    train_rf(X_train, y_train, X_test, y_test)

