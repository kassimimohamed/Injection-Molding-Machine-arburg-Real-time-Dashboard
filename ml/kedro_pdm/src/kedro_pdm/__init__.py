"""Kedro-Pipeline des PdM-Projekts (Modell T5).

Die Fachlogik liegt unverändert in ml/src/pdm; die Knoten dieses Pakets rufen diese Funktionen in fester
Reihenfolge auf. Kedro übernimmt Datenkatalog (Ein- und Ausgaben), Abhängigkeiten zwischen den Schritten und die Visualisierung (Kedro-Viz).
"""
__version__ = "1.0.0"
