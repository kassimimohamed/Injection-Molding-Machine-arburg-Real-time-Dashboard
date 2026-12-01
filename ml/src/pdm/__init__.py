"""Anomalieerkennung für die ARBURG ALLROUNDER 370 A – finales Modell T5 (A / Autoencoder; Fensterkorrektur pdm.window).

Ein Modul je Schritt der Pipeline: Daten → Aufteilung → Phasenprüfung → Merkmale → Merkmalsauswahl →
Rezepturbereinigung (Residuen) → PCA → Modelle → Grenzwert → Bewertung.
"""
