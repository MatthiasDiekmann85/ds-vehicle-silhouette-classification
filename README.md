# Fahrzeugklassifikation mit Supervised und Unsupervised Learning

![Tests](https://github.com/MatthiasDiekmann85/vehicle-silhouette-classification/actions/workflows/tests.yml/badge.svg)

Dieses Projekt untersucht, wie gut sich Fahrzeuge allein anhand von 18 geometrischen Silhouettenmerkmalen unterscheiden lassen. Zwei komplementäre Analysen betrachten dieselbe Datenbasis: eine überwachte Klassifikation mit bekannten Klassenlabels und ein unüberwachtes Clustering ohne Nutzung der Labels beim Modelltraining.

## Ziel

Der Supervised-Teil vergleicht logistische Regression, Random Forest sowie lineare und RBF-basierte Support Vector Machines für die Klassen `bus`, `car` und `van`. Der Unsupervised-Teil prüft mit PCA, K-Means und DBSCAN, ob die geometrischen Merkmale auch ohne Zielvariable eine belastbare Clusterstruktur bilden.

## Zentrale Ergebnisse

| Analyse | Verfahren | Kennzahl | Ergebnis |
| --- | --- | --- | ---: |
| Supervised | SVM mit RBF-Kernel | Holdout-Accuracy | **97,06 %** |
| Supervised | Random Forest | Holdout-Accuracy | 95,29 % |
| Supervised | Logistische Regression | Holdout-Accuracy | 93,53 % |
| Supervised | SVM mit linearem Kernel | Holdout-Accuracy | 93,53 % |
| Unsupervised | K-Means, `k=3` | Silhouette-Score | **0,418** |
| Unsupervised | PCA | Komponenten für mindestens 95 % Varianz | 7 |
| Unsupervised | DBSCAN, `eps=1,5` | Rauschpunkte | 73 von 676 |

Die SVM mit RBF-Kernel wurde im gespeicherten Lauf als wichtigstes Klassifikationsmodell gewählt, weil sie auf dem gemeinsamen 170-Zeilen-Holdout die höchste Accuracy und eine ausgewogene klassenweise Leistung erreicht. Von 170 Fahrzeugen wurden 165 korrekt klassifiziert; die Klasse `bus` wurde vollständig erkannt. Der fachliche Preis ist eine geringere Interpretierbarkeit als beim Random Forest.

![Confusion Matrices der vier überwachten Modelle](results/supervised_confusion_matrices.png)

K-Means erreicht bei `k=3` den höchsten gespeicherten Silhouette-Score. Die Clustergrößen `233`, `435` und `8` zeigen jedoch, dass die unüberwachte Struktur deutlich unausgewogener ist als die bekannten Fahrzeugklassen. DBSCAN bildet bei den geprüften Parametern nur zwei Cluster und markiert rund 10,8 % der Trainingspunkte als Rauschen.

![Silhouette-Scores der geprüften K-Means-Modelle](results/kmeans_silhouette_scores.png)

Alle maschinenlesbaren Kennzahlen, Parameter und Confusion Matrices stehen unter [results](results/).

## Methodik

### Gemeinsame Vorbereitung

1. Datenstruktur, Datentypen, fehlende Werte und deskriptive Statistiken prüfen.
2. 41 fehlende numerische Werte durch den Median der jeweiligen Spalte ersetzen.
3. Die 18 Silhouettenmerkmale von der Zielspalte trennen und die Daten mit `random_state=42` stratifiziert in 80 % Training und 20 % Holdout teilen.

### Supervised Learning

1. Die Zielklassen per Label Encoder in `bus=0`, `car=1` und `van=2` überführen.
2. Nach dem Split einen StandardScaler ausschließlich auf den Trainingsmerkmalen fitten und auf Training und Holdout anwenden.
3. Logistische Regression, Random Forest, lineare SVM und RBF-SVM auf demselben Trainingssplit fitten.
4. Die Modelle anhand von Accuracy, Confusion Matrix sowie Precision, Recall und F1 je Klasse vergleichen.

### Unsupervised Learning

1. Die Merkmale auf dem Gesamtdatensatz standardisieren und anschließend den stratifizierten Split bilden.
2. PCA auf den Trainingsmerkmalen fitten und auf sieben Komponenten für mindestens 95 % erklärte Varianz reduzieren.
3. K-Means für `k=2` bis `k=10` anhand von Inertia und Silhouette-Score vergleichen.
4. K-Means mit `k=3` und DBSCAN mit mehreren `eps`-Werten auf den Trainingsdaten untersuchen.

## Datenquelle

Grundlage ist der UCI-Datensatz [Statlog (Vehicle Silhouettes)](https://archive.ics.uci.edu/dataset/149/statlog%2Bvehicle%2Bsilhouettes), DOI `10.24432/C5HG6N`, von Pete Mowforth und Barry Shepherd. UCI veröffentlicht ihn unter [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Die im Projektlauf verwendete `vehicle.csv` enthält 846 Zeilen, 18 numerische Merkmale und die Zielspalte `class`.

Rohdaten sind trotz geklärter Datensatzlizenz bewusst nicht Teil dieses Repositorys. Herkunft, Schema, Abweichungen vom offiziellen UCI-Archiv und Downloadhinweise sind in [data/README.md](data/README.md) dokumentiert.

## Projektstruktur

```text
.
├── .github/
│   └── workflows/
│       └── tests.yml
├── LICENSE
├── notebooks/
│   ├── fahrzeugklassifikation_supervised.ipynb
│   └── fahrzeugklassifikation_unsupervised.ipynb
├── data/
│   └── README.md
├── results/
│   ├── metrics.json
│   ├── supervised_model_comparison.csv
│   ├── confusion_matrices.csv
│   ├── classification_report_svm_rbf.csv
│   ├── kmeans_model_selection.csv
│   └── zwei aggregierte Ergebnisgrafiken
├── tests/
│   └── test_repository_contract.py
├── .python-version
├── pyproject.toml
└── uv.lock
```

## Installation und Ausführung

Die finalen Kursnotebooks nennen Python 3 als Kernel. Patchversion und Bibliotheksversionen sind dort offen. Die lokale Umgebung verwendet folgende Näherungen.

| Komponente | Version | Einordnung |
| --- | --- | --- |
| Python | 3.11.16 | Näherung für den Kurszeitraum |
| matplotlib | 3.9.2 | Näherung aus der bisherigen Projektkonfiguration |
| NumPy | 2.0.2 | Näherung aus der bisherigen Projektkonfiguration |
| pandas | 2.2.2 | Näherung aus der bisherigen Projektkonfiguration |
| scikit-learn | 1.6.1 | Näherung aus der bisherigen Projektkonfiguration |
| seaborn | 0.13.2 | Näherung aus der bisherigen Projektkonfiguration |
| ipykernel | 6.29.5 | Näherung für die lokale Kernelregistrierung |
| nbclient | 0.10.2 | Näherung für lokale Notebook-Prüfläufe |

Mit uv die Projektumgebung aus der Sperrdatei einrichten und den Kernel für Jupyter registrieren.

```powershell
uv sync --locked
uv run --locked python -m ipykernel install --user --name ds_machinelearning_projekt --display-name "DS_MachineLearning_Projekt (Python 3.11.16)"
```

Für eine lokale Ausführung:

1. Außerhalb des Projekts einen Arbeitsordner mit den Unterordnern `notebooks/` und `data/` anlegen. Die Notebook-Kopien unter `notebooks/` ablegen und die passende Datei gemäß [Datenhinweis](data/README.md) als `data/vehicle.csv` bereitstellen.
2. In Jupyter oder der IDE die Notebook-Kopie öffnen und den Kernel `DS_MachineLearning_Projekt (Python 3.11.16)` auswählen.
3. Die Kopie mit ihrem Notebook-Ordner als Arbeitsverzeichnis ausführen.

Die veröffentlichten Ergebnisdateien wurden nicht durch einen neuen Lauf erzeugt, sondern ausschließlich aus den gespeicherten Ausgaben der finalen Notebooks abgeleitet.

Die Repository-Prüfung benötigt nur die Python-Standardbibliothek:

```powershell
uv run --locked python -B -m unittest discover -s tests -v
```

## Grenzen und nächste Schritte

- Die Modellwahl basiert auf einem einzelnen Holdout-Split. Da derselbe Holdout auch zum Vergleich der vier Modelle dient, ist die berichtete Leistung keine unabhängige finale Schätzung. Eine verschachtelte oder zumindest stratifizierte Cross-Validation wäre belastbarer.
- Median-Imputation und im Unsupervised-Notebook auch die Standardisierung erfolgen vor dem Split auf dem Gesamtdatensatz. Das ist eine leichte Form von Data Leakage und sollte in einer Folgestudie in eine ausschließlich auf Trainingsdaten gefittete Pipeline überführt werden.
- Die ursprünglichen UCI-Klassen `opel` und `saab` wurden zu `car` zusammengeführt. Das vereinfacht die Aufgabe von vier auf drei Zielklassen.
- Der K-Means-Silhouette-Score von `0,418` beschreibt nur eine moderate Trennung; das sehr kleine dritte Cluster spricht gegen eine direkte fachliche Gleichsetzung von Clustern und Fahrzeugklassen.
- Für exakte Reproduktion ist die dokumentierte 846-Zeilen-Projektvariante erforderlich. Das aktuelle UCI-Archiv liefert dieselben vollständigen Merkmalswerte, aber nicht die 41 im Projektstand vorhandenen Leerwerte.
- Sinnvolle nächste Schritte sind eine leakage-freie Pipeline, wiederholte stratifizierte Cross-Validation, systematische Hyperparametersuche, Kalibrierung der SVM und ein externer Testdatensatz.
