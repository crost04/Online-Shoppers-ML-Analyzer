# Online Shoppers ML Analyzer

Interaktives Expertensystem, das sichtbar macht, was hinter einer Klassifikationsschwelle steckt: Wie viele Käufer erkenne ich – und wie viele Fehlalarme kaufe ich mir dafür ein?

Projektarbeit in den Fächern Maschinelles Lernen und Datenanalyse & Statistik meiner Weiterbildung zum staatlich geprüften KI-Techniker.

## Worum es geht

Grundlage ist das *Online Shoppers Purchasing Intention Dataset* mit rund 12.300 Sitzungen eines Onlineshops. Zielgröße ist `Revenue` – ob eine Sitzung zu einem Kauf führte.

Statt nur eine Accuracy auszugeben, ist daraus eine Desktop-Anwendung geworden, in der man die Entscheidungsschwelle selbst am Drehregler verstellt und in Echtzeit sieht, was mit Precision, Recall und F1-Score passiert.

## Was die Anwendung zeigt

Ein **Drehregler (QDial)** für die simulierte Exit-Rate von 0,000 bis 0,200. Dahinter liegt eine **logistische Regression** auf dem Merkmal `ExitRates`, die zu jedem Schwellwert die Kaufwahrscheinlichkeit vorhersagt.

Live berechnet werden **Precision, Recall und F1-Score** der Regel „Exit-Rate < Schwelle", gemessen gegen die tatsächlichen Käufe. Die **Konfusionsmatrix** steht bewusst in absoluten Zahlen statt in Prozent – korrekt erkannte Käufer gegen Fehlalarme, weil das die betriebswirtschaftliche Folge greifbarer macht. Ein **Balkendiagramm** der drei Kennzahlen ist über den Qt-Backend von Matplotlib eingebettet.

Die Schaltfläche **„KI-Analyse"** durchsucht alle 201 möglichen Schwellwerte und stellt den Regler auf das F1-Optimum.

## Warum das interessanter ist als eine einzelne Zahl

Nur ein kleiner Teil der Sitzungen endet mit einem Kauf. Ein Modell, das immer „kein Kauf" sagt, erreicht deshalb schon eine hohe Accuracy und ist trotzdem wertlos.

Am Drehregler wird der eigentliche Zielkonflikt sichtbar: Wer die Schwelle großzügig setzt, erwischt fast alle Käufer, spielt seine Kampagne aber an Tausende aus, die ohnehin nicht gekauft hätten. Wer sie eng setzt, trifft präzise und übersieht den Großteil des Umsatzes. Genau diese Abwägung ist eine betriebswirtschaftliche Entscheidung, keine technische – und sie lässt sich am Regler in wenigen Sekunden durchspielen.

## Technik

| Bereich | Eingesetzt |
|---|---|
| Oberfläche | PySide6 (Qt) |
| Modell | `LogisticRegression` aus scikit-learn |
| Kennzahlen | `precision_score`, `recall_score`, `f1_score`, `confusion_matrix` |
| Diagramm | Matplotlib mit `FigureCanvasQTAgg` im Qt-Fenster |
| Daten | pandas |

## Grenzen

Das Modell nutzt bewusst nur ein einziges Merkmal. Für eine höhere Trefferquote wären mehrere Merkmale und ein stärkerer Klassifikator nötig – dann ließe sich der Zusammenhang zwischen Stellgröße und Ergebnis aber nicht mehr an einem Regler zeigen. Für den Zweck dieser Anwendung, das Verhältnis von Precision und Recall begreifbar zu machen, war die Reduktion auf eine Stellschraube die richtige Entscheidung.

## Starten

```bash
pip install pandas scikit-learn matplotlib PySide6
python online_shoppers_analyse.py
```

Die Datei `online_shoppers_intention.csv` muss im selben Ordner liegen.

## Datenquelle

Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository.

---

*Christian Rost · Weiterbildung zum staatlich geprüften KI-Techniker*
