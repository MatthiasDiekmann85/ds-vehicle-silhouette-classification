import csv
import hashlib
import json
import os
import re
import unittest
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    "supervised": {
        "path": REPOSITORY_ROOT / "notebooks" / "fahrzeugklassifikation_supervised.ipynb",
        "cells": 109,
        "code_cells": 41,
        "loader_index": 7,
        "redacted_outputs": {7, 69},
        "analysis_code_sha256": "5f4e6c9a712782c2d821dde93fd9e1792eda4fa345db87f92787a50b02c53e03",
    },
    "unsupervised": {
        "path": REPOSITORY_ROOT / "notebooks" / "fahrzeugklassifikation_unsupervised.ipynb",
        "cells": 79,
        "code_cells": 29,
        "loader_index": 8,
        "redacted_outputs": {8},
        "analysis_code_sha256": "6432bfcbd474ef3608ebd8e2fdc0d0bed61ed8f469891a9f2093eb52c42ba9a8",
    },
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def repository_files():
    for folder, directories, filenames in os.walk(REPOSITORY_ROOT):
        if Path(folder) == REPOSITORY_ROOT:
            directories[:] = [
                name for name in directories
                if name not in {".git", ".venv"} and not name.startswith(".venv.")
            ]
        for filename in filenames:
            yield Path(folder) / filename


def cell_source(cell):
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def analysis_code_hash(notebook, loader_index):
    sources = [
        cell_source(cell)
        for index, cell in enumerate(notebook["cells"])
        if cell.get("cell_type") == "code" and index != loader_index
    ]
    payload = json.dumps(
        sources,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class PortfolioRepositoryContractTests(unittest.TestCase):
    def test_required_public_tree_exists(self):
        required = {
            "README.md",
            ".gitignore",
            ".gitattributes",
            ".python-version",
            "pyproject.toml",
            "uv.lock",
            "data/README.md",
            "notebooks/fahrzeugklassifikation_supervised.ipynb",
            "notebooks/fahrzeugklassifikation_unsupervised.ipynb",
            "results/metrics.json",
            "results/supervised_model_comparison.csv",
            "results/confusion_matrices.csv",
            "results/classification_report_svm_rbf.csv",
            "results/kmeans_model_selection.csv",
            "results/supervised_confusion_matrices.png",
            "results/kmeans_silhouette_scores.png",
        }
        missing = [path for path in sorted(required) if not (REPOSITORY_ROOT / path).is_file()]
        self.assertEqual(missing, [])

    def test_notebooks_are_valid_executed_and_output_safe(self):
        for name, contract in NOTEBOOKS.items():
            with self.subTest(notebook=name):
                notebook = read_json(contract["path"])
                self.assertEqual(notebook["nbformat"], 4)
                self.assertEqual(len(notebook["cells"]), contract["cells"])
                code_cells = [
                    cell for cell in notebook["cells"] if cell.get("cell_type") == "code"
                ]
                self.assertEqual(len(code_cells), contract["code_cells"])
                self.assertTrue(
                    all(isinstance(cell.get("execution_count"), int) for cell in code_cells)
                )
                outputs = [
                    output
                    for cell in code_cells
                    for output in cell.get("outputs", [])
                ]
                self.assertEqual(
                    [output for output in outputs if output.get("output_type") == "error"],
                    [],
                )
                self.assertEqual(
                    [
                        output
                        for output in outputs
                        if output.get("output_type") == "stream"
                        and output.get("name") == "stderr"
                    ],
                    [],
                )
                for index in contract["redacted_outputs"]:
                    self.assertEqual(notebook["cells"][index].get("outputs", []), [])
                for cell in notebook["cells"]:
                    metadata = cell.get("metadata", {})
                    self.assertTrue(
                        {"colab", "executionInfo", "outputId"}.isdisjoint(metadata)
                    )
                    for output in cell.get("outputs", []):
                        data = output.get("data", {})
                        self.assertTrue(
                            all(
                                not mime.startswith("application/vnd.google.colaboratory")
                                for mime in data
                            )
                        )

    def test_notebooks_contain_no_private_links_paths_or_embedded_course_images(self):
        forbidden = (
            "drive.google.com",
            "colab.research.google.com",
            "C:\\Users\\",
            "/home/",
            "data:image/png;base64",
        )
        for name, contract in NOTEBOOKS.items():
            with self.subTest(notebook=name):
                notebook_text = contract["path"].read_text(encoding="utf-8")
                for marker in forbidden:
                    self.assertNotIn(marker, notebook_text)
                notebook = read_json(contract["path"])
                loader = cell_source(notebook["cells"][contract["loader_index"]])
                self.assertIn("../data/vehicle.csv", loader)

    def test_non_loader_analysis_code_matches_final_sources(self):
        metrics = read_json(REPOSITORY_ROOT / "results" / "metrics.json")
        for name, contract in NOTEBOOKS.items():
            with self.subTest(notebook=name):
                notebook = read_json(contract["path"])
                self.assertEqual(
                    analysis_code_hash(notebook, contract["loader_index"]),
                    contract["analysis_code_sha256"],
                )
                self.assertEqual(
                    hashlib.sha256(contract["path"].read_bytes()).hexdigest(),
                    metrics["provenance"]["source_notebooks"][name][
                        "public_copy_sha256"
                    ],
                )

    def test_supervised_metrics_match_confusion_matrices(self):
        metrics = read_json(REPOSITORY_ROOT / "results" / "metrics.json")
        with (REPOSITORY_ROOT / "results" / "confusion_matrices.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        matrices = defaultdict(list)
        for row in rows:
            matrices[row["model"]].append(
                [int(row["pred_bus"]), int(row["pred_car"]), int(row["pred_van"])]
            )

        for model, published in metrics["supervised"]["models"].items():
            with self.subTest(model=model):
                matrix = matrices[model]
                self.assertEqual(matrix, published["confusion_matrix"])
                correct = sum(matrix[index][index] for index in range(3))
                total = sum(sum(row) for row in matrix)
                self.assertAlmostEqual(correct / total, published["accuracy"], places=12)

        best = max(
            metrics["supervised"]["models"],
            key=lambda model: metrics["supervised"]["models"][model]["accuracy"],
        )
        self.assertEqual(best, metrics["supervised"]["selected_model"])

        with (REPOSITORY_ROOT / "results" / "supervised_model_comparison.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            comparison = list(csv.DictReader(handle))
        self.assertEqual(
            [row["model"] for row in comparison],
            sorted(
                metrics["supervised"]["models"],
                key=lambda model: metrics["supervised"]["models"][model]["accuracy"],
                reverse=True,
            ),
        )
        for row in comparison:
            published = metrics["supervised"]["models"][row["model"]]
            self.assertEqual(row["display_name"], published["display_name"])
            self.assertAlmostEqual(float(row["accuracy"]), published["accuracy"], places=12)

    def test_best_model_classification_report_matches_matrix(self):
        metrics = read_json(REPOSITORY_ROOT / "results" / "metrics.json")
        model = metrics["supervised"]["selected_model"]
        matrix = metrics["supervised"]["models"][model]["confusion_matrix"]
        with (REPOSITORY_ROOT / "results" / "classification_report_svm_rbf.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            report_rows = {row["label"]: row for row in csv.DictReader(handle)}
        for index, label in enumerate(("bus", "car", "van")):
            true_positive = matrix[index][index]
            support = sum(matrix[index])
            predicted = sum(row[index] for row in matrix)
            precision = true_positive / predicted
            recall = true_positive / support
            f1_score = 2 * precision * recall / (precision + recall)
            self.assertAlmostEqual(float(report_rows[label]["precision"]), precision, places=12)
            self.assertAlmostEqual(float(report_rows[label]["recall"]), recall, places=12)
            self.assertAlmostEqual(float(report_rows[label]["f1_score"]), f1_score, places=12)
            self.assertEqual(int(report_rows[label]["support"]), support)

    def test_unsupervised_metrics_are_internally_consistent(self):
        metrics = read_json(REPOSITORY_ROOT / "results" / "metrics.json")
        with (REPOSITORY_ROOT / "results" / "kmeans_model_selection.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            kmeans_rows = list(csv.DictReader(handle))
        selected = metrics["unsupervised"]["kmeans"]
        best_row = max(kmeans_rows, key=lambda row: float(row["silhouette_score"]))
        self.assertEqual(int(best_row["k"]), selected["selected_k"])
        self.assertAlmostEqual(
            float(best_row["silhouette_score"]),
            selected["silhouette_score"],
            places=12,
        )
        self.assertAlmostEqual(float(best_row["inertia"]), selected["inertia"], places=12)
        train_rows = metrics["run"]["train_rows"]
        self.assertEqual(sum(selected["cluster_sizes"]), train_rows)
        dbscan = metrics["unsupervised"]["dbscan"]
        self.assertEqual(sum(dbscan["label_counts"].values()), train_rows)
        self.assertEqual(dbscan["label_counts"]["-1"], dbscan["noise_points"])

    def test_readme_headline_metrics_match_machine_readable_results(self):
        metrics = read_json(REPOSITORY_ROOT / "results" / "metrics.json")
        readme = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
        models = metrics["supervised"]["models"]
        for model in ("svm_rbf", "random_forest", "logistic_regression", "svm_linear"):
            percentage = f'{models[model]["accuracy"] * 100:.2f}'.replace(".", ",")
            self.assertIn(f"{percentage} %", readme)
        unsupervised = metrics["unsupervised"]
        self.assertIn(
            str(unsupervised["kmeans"]["silhouette_score"]).replace(".", ","),
            readme,
        )
        self.assertIn(
            str(unsupervised["pca"]["components_for_95_percent_variance"]),
            readme,
        )
        self.assertIn(
            f'{unsupervised["dbscan"]["noise_points"]} von {metrics["run"]["train_rows"]}',
            readme,
        )

    def test_private_raw_and_row_level_files_are_absent(self):
        forbidden_names = {
            "vehicle.csv",
            "Bewertung_Unsupervised.txt",
            "Aufgabenstellung_und_Live_Session_2025_10_24.ipynb",
            "Machine_Learning_Projekt_GRUPPE.ipynb",
            "Projektbild_Supervised.png",
            "Projektbild_Unsupervised.png",
        }
        published = list(repository_files())
        self.assertTrue(forbidden_names.isdisjoint(path.name for path in published))
        self.assertEqual(
            [path for path in published if path.suffix.lower() in {".zip", ".joblib", ".pkl"}],
            [],
        )
        data_files = [
            path.relative_to(REPOSITORY_ROOT).as_posix()
            for path in (REPOSITORY_ROOT / "data").rglob("*")
            if path.is_file()
        ]
        self.assertEqual(data_files, ["data/README.md"])

    def test_text_files_contain_no_known_secrets_or_absolute_user_paths(self):
        patterns = {
            "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
            "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
            "AWS key": re.compile(r"AKIA[0-9A-Z]{16}"),
            "assigned secret": re.compile(
                r"(?i)(?:api[_-]?key|password|secret|token)\s*[:=]\s*['\"][^'\"]{8,}"
            ),
            "Windows user path": re.compile(r"(?i)[A-Z]:\\Users\\"),
            "Unix user path": re.compile(r"/(?:home|Users)/[^/\s]+/"),
            "private course link": re.compile(
                r"https?://(?:drive\.google\.com|colab\.research\.google\.com)"
            ),
        }
        text_suffixes = {".md", ".txt", ".json", ".csv", ".py", ".ipynb"}
        findings = []
        for path in repository_files():
            if path.suffix.lower() not in text_suffixes and path.name not in {
                ".gitignore",
                ".gitattributes",
            }:
                continue
            text = path.read_text(encoding="utf-8")
            for label, pattern in patterns.items():
                if pattern.search(text):
                    findings.append(f"{path.relative_to(REPOSITORY_ROOT)}: {label}")
        self.assertEqual(findings, [])

    def test_local_readme_links_resolve(self):
        missing = []
        link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
        for markdown_path in repository_files():
            if markdown_path.suffix.lower() != ".md":
                continue
            text = markdown_path.read_text(encoding="utf-8")
            for raw_target in link_pattern.findall(text):
                target = raw_target.strip().split(maxsplit=1)[0].strip("<>")
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                relative_target = unquote(target.split("#", 1)[0])
                resolved = (markdown_path.parent / relative_target).resolve()
                if not resolved.exists():
                    missing.append(f"{markdown_path.relative_to(REPOSITORY_ROOT)} -> {target}")
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
