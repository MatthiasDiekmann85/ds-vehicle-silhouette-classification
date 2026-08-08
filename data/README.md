# Datenhinweis

Dieses Repository enthält bewusst keine Roh- oder Trainingsdaten. Das Notebook erwartet die Datei `vehicle.csv` unter `data/vehicle.csv`; `.gitignore` verhindert deren Aufnahme in Git.

## Offizielle Quelle und Lizenz

- Datensatz: [Statlog (Vehicle Silhouettes)](https://archive.ics.uci.edu/dataset/149/statlog%2Bvehicle%2Bsilhouettes)
- Herausgeber: UCI Machine Learning Repository
- Urheber: Pete Mowforth und Barry Shepherd
- DOI: [10.24432/C5HG6N](https://doi.org/10.24432/C5HG6N)
- Lizenz: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

CC BY 4.0 erlaubt Weitergabe und Bearbeitung bei angemessener Namensnennung. Die Rohdaten bleiben hier dennoch außerhalb des Public-Scope; das Repository veröffentlicht nur Schema, Provenienz und aggregierte Ergebnisse.

## Tatsächlich verwendeter Projektstand

| Eigenschaft | Wert |
| --- | --- |
| Dateiname | `vehicle.csv` |
| Größe | 55.762 Bytes |
| SHA-256 | `041f174218c1762eb8f368343274b6f9f1fddb5e40d7f540852ecb2efc42e8ac` |
| Format | CSV, Komma, UTF-8 mit BOM |
| Zeilen | 846 Datenzeilen plus Kopfzeile |
| Spalten | 18 numerische Merkmale plus `class` |
| Fehlende Werte | 41 Zellen in 33 Zeilen |
| Klassen | `bus` 218, `car` 429, `van` 199 |

Der in beiden finalen Notebooks verwendete Download und die lokale Projektdatei sind byteidentisch. Gegen das am 8. August 2026 heruntergeladene offizielle UCI-Archiv wurde außerdem geprüft:

- alle 846 Zeilen stehen in derselben Reihenfolge,
- alle vorhandenen numerischen Merkmalswerte stimmen exakt,
- `opel` und `saab` wurden im Projektstand zu `car` zusammengeführt,
- ausschließlich 41 numerische Werte wurden im Projektstand zu Leerwerten.

Die UCI-Webseite nennt derzeit 946 Instanzen, während ihr tatsächlich ausgeliefertes Archiv 846 Datensätze enthält. Für dieses Repository gilt der verifizierte Datei- und Zeilenstand, nicht die abweichende Portalzahl.

## Schema

| Spalte | Rolle |
| --- | --- |
| `compactness` | numerisches Silhouettenmerkmal |
| `circularity` | numerisches Silhouettenmerkmal |
| `distance_circularity` | numerisches Silhouettenmerkmal |
| `radius_ratio` | numerisches Silhouettenmerkmal |
| `pr.axis_aspect_ratio` | numerisches Silhouettenmerkmal |
| `max.length_aspect_ratio` | numerisches Silhouettenmerkmal |
| `scatter_ratio` | numerisches Silhouettenmerkmal |
| `elongatedness` | numerisches Silhouettenmerkmal |
| `pr.axis_rectangularity` | numerisches Silhouettenmerkmal |
| `max.length_rectangularity` | numerisches Silhouettenmerkmal |
| `scaled_variance` | numerisches Silhouettenmerkmal |
| `scaled_variance.1` | numerisches Silhouettenmerkmal |
| `scaled_radius_of_gyration` | numerisches Silhouettenmerkmal |
| `scaled_radius_of_gyration.1` | numerisches Silhouettenmerkmal |
| `skewness_about` | numerisches Silhouettenmerkmal |
| `skewness_about.1` | numerisches Silhouettenmerkmal |
| `skewness_about.2` | numerisches Silhouettenmerkmal |
| `hollows_ratio` | numerisches Silhouettenmerkmal |
| `class` | Zielklasse `bus`, `car` oder `van` |

## Download und Reproduktion

Das offizielle Archiv kann über die UCI-Seite oder in Python mit dem von UCI dokumentierten Paket `ucimlrepo` und der Dataset-ID `149` bezogen werden. Für eine an das Projekt angenäherte Fassung müssen die neun Datendateien zusammengeführt, die obigen Spaltennamen ergänzt und `opel` sowie `saab` zu `car` gemappt werden.

Diese offizielle Fassung enthält jedoch keine fehlenden Werte. Sie reproduziert deshalb die gespeicherten Projektergebnisse nicht exakt. Für eine exakte Wiederholung ist die oben gehashte Projektvariante erforderlich; sie darf lokal unter `data/vehicle.csv` liegen, wird aber nicht committed.
