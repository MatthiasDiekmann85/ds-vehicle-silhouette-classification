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

Die im Projektlauf verwendete `vehicle.csv` enthält 846 Zeilen, 18 numerische Merkmale und die Zielspalte `class`. Ihr SHA-256 ist `041f174218c1762eb8f368343274b6f9f1fddb5e40d7f540852ecb2efc42e8ac`. Der in beiden finalen Notebooks referenzierte Download wurde read-only geprüft und ist byteidentisch mit dieser lokalen Projektdatei.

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
└── requirements.txt
```

## Installation und Ausführung

Als kompatible Portfolio-Referenzumgebung ist Python 3.12 mit festgehaltenen Kernbibliotheken vorgesehen. Die exakten Paketversionen des ursprünglichen Colab-Laufs waren nicht im Notebook gespeichert.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Für eine lokale Ausführung:

1. Die benötigte Datei gemäß [Datenhinweis](data/README.md) als `data/vehicle.csv` bereitstellen.
2. Jupyter oder die Notebook-Unterstützung einer IDE verwenden.
3. Das jeweilige Notebook aus dem Ordner `notebooks` öffnen und nur bei passender Datenbasis vollständig ausführen.

Die veröffentlichten Ergebnisdateien wurden nicht durch einen neuen Lauf erzeugt, sondern ausschließlich aus den gespeicherten Ausgaben der finalen Notebooks abgeleitet.

Die Repository-Prüfung benötigt nur die Python-Standardbibliothek:

```powershell
python -m unittest discover -s tests -v
```

## Veröffentlichungssanitisierung

Die beiden fachlichen Endstände bleiben getrennt erhalten. Für die öffentliche Kopie wurden:

- private Google-Drive- und Colab-Links durch relative beziehungsweise offizielle Quellen ersetzt,
- eingebettete Projekt-/Kursbilder aus Markdown-Zellen entfernt,
- gespeicherte Ausgaben mit zehn Rohdatenzeilen und dem vollständigen Labelvektor geleert,
- personenbezogene Colab-Ausführungsmetadaten und proprietäre Colab-Ausgabeformate entfernt.

Ausführungszähler, aggregierte Tabellen, Reports und Diagramme blieben erhalten. Außer den zwei notwendigen Datenladezellen sind sämtliche Codequellen identisch mit den finalen Originalen. Die Notebooks wurden nach der Sanitisierung bewusst nicht neu ausgeführt.

## Grenzen und nächste Schritte

- Die Modellwahl basiert auf einem einzelnen Holdout-Split. Da derselbe Holdout auch zum Vergleich der vier Modelle dient, ist die berichtete Leistung keine unabhängige finale Schätzung. Eine verschachtelte oder zumindest stratifizierte Cross-Validation wäre belastbarer.
- Median-Imputation und im Unsupervised-Notebook auch die Standardisierung erfolgen vor dem Split auf dem Gesamtdatensatz. Das ist eine leichte Form von Data Leakage und sollte in einer Folgestudie in eine ausschließlich auf Trainingsdaten gefittete Pipeline überführt werden.
- Die ursprünglichen UCI-Klassen `opel` und `saab` wurden zu `car` zusammengeführt. Das vereinfacht die Aufgabe von vier auf drei Zielklassen.
- Der K-Means-Silhouette-Score von `0,418` beschreibt nur eine moderate Trennung; das sehr kleine dritte Cluster spricht gegen eine direkte fachliche Gleichsetzung von Clustern und Fahrzeugklassen.
- Für exakte Reproduktion ist die dokumentierte 846-Zeilen-Projektvariante erforderlich. Das aktuelle UCI-Archiv liefert dieselben vollständigen Merkmalswerte, aber nicht die 41 im Projektstand vorhandenen Leerwerte.
- Sinnvolle nächste Schritte sind eine leakage-freie Pipeline, wiederholte stratifizierte Cross-Validation, systematische Hyperparametersuche, Kalibrierung der SVM und ein externer Testdatensatz.
