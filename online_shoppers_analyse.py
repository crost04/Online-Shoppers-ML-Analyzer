# =================================================================
# 1. IMPORTE: Die Werkzeuge für Grafik, KI und Fenster
# =================================================================
import sys  # Systembefehle (z.B. Programm beenden)
import os  # Dateipfade (um die CSV-Datei zu finden)
import pandas as pd  # Tabellen-Verarbeitung (lädt die Daten)
import matplotlib.pyplot as plt  # Tool für Diagramme
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas  # Bringt Grafik ins Fenster
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QDial,
                               QLabel, QPushButton, QFrame, QHBoxLayout, QGridLayout)  # UI-Bauteile
from PySide6.QtCore import Qt  # Hilfsklasse für Text-Ausrichtung
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix  # Statistik-Kennzahlen
from sklearn.linear_model import LogisticRegression  # Die KI: Logistische Regression


# =================================================================
# 2. GRAFIK-KLASSE: Erstellt den Bereich für das Balkendiagramm
# =================================================================
class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=3, dpi=100):
        # Erstellt die Figur und das Koordinatensystem
        self.fig, self.ax = plt.subplots(figsize=(width, height), dpi=dpi)
        # Sorgt für saubere Abstände zum Rand
        self.fig.tight_layout(pad=3.0)
        super(MplCanvas, self).__init__(self.fig)


# =================================================================
# 3. HAUPT-ANWENDUNG: Das interaktive KI-Expertensystem
# =================================================================
class ShopperAiExpert(QWidget):
    def __init__(self):
        super().__init__()

        # --- DATEN-LOADER ---
        script_dir = os.path.dirname(os.path.abspath(__file__))  # Ordner des Skripts finden
        file_path = os.path.join(script_dir, 'online_shoppers_intention.csv')  # Pfad zur CSV

        try:
            self.df = pd.read_csv(file_path)  # Tabelle laden
        except:
            print("Fehler: CSV-Datei nicht gefunden!")
            sys.exit()

        # --- KI-KERN (Logistische Regression) ---
        self.model = LogisticRegression()  # Modell erstellen
        self.model.fit(self.df[['ExitRates']].values , self.df['Revenue'])  # KI trainieren

        # --- FENSTER-DESIGN ---
        self.setWindowTitle("KI-Expertensystem: Optimierte Ansicht")  # Titel
        self.setMinimumSize(850, 950)  # Fenstergröße festlegen

        # --- UI-ELEMENTE ERSTELLEN ---

        # 1. Gelbe Info-Box oben
        self.label_info = QLabel("Bedienung: 1. Rad drehen | 2. Blaue KI-Analyse klicken | 3. Statistik prüfen")
        self.label_info.setStyleSheet(
            "background-color: #fff3cd; padding: 10px; border-radius: 5px; font-weight: bold;")
        self.label_info.setAlignment(Qt.AlignCenter)

        # 2. Drehregler & Titel
        self.label_dial_title = QLabel("Simulierte Exit-Rate: 0.000")
        self.label_dial_title.setAlignment(Qt.AlignCenter)
        self.label_dial_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #2980b9;")
        self.dial = QDial()
        self.dial.setRange(0, 200)
        self.dial.setNotchesVisible(True)

        # 3. Boards für Wahrscheinlichkeiten (Blau & Grün)
        self.layout_probs = QHBoxLayout()
        self.frame_now = QFrame()
        self.frame_now.setStyleSheet("background-color: #34495e; border-radius: 12px;")
        self.label_prob_now = QLabel("IST-Wert Wkt.\n0.0%")
        self.label_prob_now.setAlignment(Qt.AlignCenter)
        self.label_prob_now.setStyleSheet("color: white; font-weight: bold; font-size: 15px; padding: 10px;")
        QVBoxLayout(self.frame_now).addWidget(self.label_prob_now)

        self.frame_best = QFrame()
        self.frame_best.setStyleSheet("background-color: #27ae60; border-radius: 12px;")
        self.label_prob_best = QLabel("KI-OPTIMUM\nZiel: ---")
        self.label_prob_best.setAlignment(Qt.AlignCenter)
        self.label_prob_best.setStyleSheet("color: white; font-weight: bold; font-size: 16px; padding: 10px;")
        QVBoxLayout(self.frame_best).addWidget(self.label_prob_best)
        self.layout_probs.addWidget(self.frame_now)
        self.layout_probs.addWidget(self.frame_best)

        # 4. DIE BLAUE ANALYSE-LEISTE (Jetzt prominent in der Mitte platziert!)
        self.btn_optimize = QPushButton("KI-ANALYSE: BESTE KAUF-CHANCE FINDEN")
        self.btn_optimize.setMinimumHeight(60)  # Button schön hoch machen
        self.btn_optimize.setStyleSheet(
            "background-color: #2980b9; color: white; font-weight: bold; font-size: 16px; border: 2px solid #1f6391;")

        # 5. Konfusionsmatrix (Grauer Kasten)
        self.matrix_frame = QFrame()
        self.matrix_frame.setStyleSheet("background-color: #ecf0f1; border: 1px solid #bdc3c7; border-radius: 8px;")
        self.matrix_layout = QGridLayout(self.matrix_frame)
        self.label_tp = QLabel("Käufer korrekt erkannt: -")
        self.label_fp = QLabel("Fehlalarme: -")
        self.label_tp.setStyleSheet("color: #27ae60; font-weight: bold;")
        self.label_fp.setStyleSheet("color: #c0392b; font-weight: bold;")
        self.matrix_layout.addWidget(QLabel("<b>STATISTIK-CHECK (Absolute Zahlen):</b>"), 0, 0, 1, 2)
        self.matrix_layout.addWidget(self.label_tp, 1, 0)
        self.matrix_layout.addWidget(self.label_fp, 1, 1)

        # 6. Grafik & Metrik-Text
        self.canvas = MplCanvas(self)
        self.label_metrics = QLabel("Hello")
        self.label_metrics.setAlignment(Qt.AlignCenter)
        self.label_metrics.setStyleSheet(
            "font-weight: bold; padding: 10px; background-color: #f7f9f9; font-size: 15px;")

        # --- HAUPTLAYOUT AUFBAU (Neue Reihenfolge für bessere Sichtbarkeit) ---
        layout = QVBoxLayout()
        layout.addWidget(self.label_info)  # 1. Info ganz oben
        layout.addWidget(self.label_dial_title)  # 2. Regler-Titel
        layout.addWidget(self.dial)  # 3. Drehregler
        layout.addLayout(self.layout_probs)  # 4. Blau/Grüne Boards

        # HIER IST JETZT DER BUTTON (In der Mitte des Bildschirms)
        layout.addWidget(self.btn_optimize)  # 5. BLAUE LEISTE

        layout.addWidget(QLabel("Ergebnis-Analyse (Statistik):"))
        layout.addWidget(self.matrix_frame)  # 6. Graue Matrix
        layout.addWidget(self.canvas)  # 7. Diagramm
        layout.addWidget(self.label_metrics)  # 8. Hello / Metriken
        self.setLayout(layout)

        # Signale verknüpfen
        self.dial.valueChanged.connect(self.update_view)
        self.btn_optimize.clicked.connect(self.run_optimization)
        self.update_view(0)

    # FUNKTION 1: Update beim Drehen
    def update_view(self, val):
        threshold = val / 1000.0  # Umrechnung
        self.label_dial_title.setText(f"Simulierte Exit-Rate: {threshold:.3f}")

        # Wahrscheinlichkeit berechnen
        prob_now = self.model.predict_proba([[threshold]])[0][1]
        self.label_prob_now.setText(f"IST-WERT WKT.\n{prob_now * 100:.1f}%")

        # Metriken berechnen
        predictions = self.df['ExitRates'] < threshold
        actual = self.df['Revenue']
        p = precision_score(actual, predictions, zero_division=0)
        r = recall_score(actual, predictions, zero_division=0)
        f = f1_score(actual, predictions, zero_division=0)

        # Absolute Zahlen für Matrix
        tn, fp, fn, tp = confusion_matrix(actual, predictions).ravel()
        self.label_tp.setText(f"Käufer korrekt erkannt: {tp}")
        self.label_fp.setText(f"Fehlalarme: {fp}")
        self.label_metrics.setText(f"Präzision: {p:.2f} | Recall: {r:.2f} | F1-Score: {f:.2f}")

        # Grafik zeichnen
        self.canvas.ax.clear()
        self.canvas.ax.grid(axis='y', linestyle='--', alpha=0.7)
        self.canvas.ax.bar(['Precision', 'Recall', 'F1-Score'], [p, r, f], color=['#3498db', '#e67e22', '#2ecc71'])
        self.canvas.ax.set_ylim(0, 1.1)
        self.canvas.draw()

    # FUNKTION 2: KI-Analyse (Das Herzstück)
    def run_optimization(self):
        best_f1, best_t = 0, 0
        for v in range(0, 201):
            t = v / 1000.0
            f = f1_score(self.df['Revenue'], self.df['ExitRates'] < t, zero_division=0)
            if f > best_f1:
                best_f1, best_t = f, t

        best_p = self.model.predict_proba([[best_t]])[0][1]
        self.label_prob_best.setText(f"KI-OPTIMUM\nZiel: {best_p * 100:.1f}%")
        self.dial.setValue(int(best_t * 1000))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ShopperAiExpert()
    window.show()
    sys.exit(app.exec())
