import json
import tkinter as tk
from tkinter import ttk, messagebox

import joblib
import numpy as np
import pandas as pd
import sklearn

RUTA_MODELO = "modelo_rendimiento.joblib"
RUTA_META = "modelo_meta.json"

# Columna del modelo -> (texto en pantalla, conversión de lo que escribe el usuario a lo que espera el modelo)
NUMERICOS = {
    "SUP_LOG": ("Superficie sembrada (ha)", np.log1p),
    "temp_media": ("Temperatura media (°C)", float),
    "precip_total": ("Precipitación total (mm)", float),
    "AÑO": ("Año de la cosecha", lambda v: int(round(v))),
    "PRECIO_ANT_LOG": ("Precio medio rural del año anterior ($/t)", np.log),
}
CATEGORICOS = {"MODALIDAD": "Modalidad", "VARIEDAD": "Variedad", "CICLO": "Ciclo"}
DEBE_SER_POSITIVO = {"SUP_LOG", "PRECIO_ANT_LOG"}


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.modelo = joblib.load(RUTA_MODELO)
        with open(RUTA_META, encoding="utf-8") as f:
            self.meta = json.load(f)
        self.vars = {}
        self.construir()
        if sklearn.__version__ != self.meta["sklearn"]:
            self.after(200, lambda: messagebox.showwarning(
                "Versión de scikit-learn",
                f"El modelo se creó con scikit-learn {self.meta['sklearn']} y aquí hay {sklearn.__version__}. "
                "Instala la misma versión para evitar errores."))

    def construir(self):
        m = self.meta
        self.title("Predicción de rendimiento")
        self.resizable(False, False)
        marco = ttk.Frame(self, padding=16)
        marco.grid()

        ttk.Label(marco, text=f"Rendimiento esperado: {m['cultivo']}",
                  font=("Segoe UI", 14, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(marco, text=f"Modelo {m['algoritmo']} ({m['experimento']}), entrenado con datos {m['anios_entrenamiento']}",
                  foreground="gray").grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 12))

        for i, col in enumerate(m["columnas"], start=2):
            if col in CATEGORICOS:
                ttk.Label(marco, text=CATEGORICOS[col]).grid(row=i, column=0, sticky="w", pady=4)
                var = tk.StringVar(value=m["defaults"][col])
                ttk.Combobox(marco, textvariable=var, values=m["categorias"][col],
                             state="readonly", width=30).grid(row=i, column=1, sticky="w", padx=8)
            else:
                etiqueta, _ = NUMERICOS[col]
                ttk.Label(marco, text=etiqueta).grid(row=i, column=0, sticky="w", pady=4)
                var = tk.StringVar(value=str(m["defaults"][col]))
                ttk.Entry(marco, textvariable=var, width=32).grid(row=i, column=1, sticky="w", padx=8)
                lo, hi = m["rangos"][col]
                ttk.Label(marco, text=f"en los datos: {lo:,.1f} a {hi:,.1f}",
                          foreground="gray").grid(row=i, column=2, sticky="w")
            self.vars[col] = var

        fila = len(m["columnas"]) + 2
        ttk.Button(marco, text="Calcular rendimiento", command=self.calcular).grid(
            row=fila, column=0, columnspan=3, pady=14)
        self.resultado = ttk.Label(marco, text="", font=("Segoe UI", 18, "bold"))
        self.resultado.grid(row=fila + 1, column=0, columnspan=3)
        self.detalle = ttk.Label(marco, text="", foreground="gray", justify="center")
        self.detalle.grid(row=fila + 2, column=0, columnspan=3, pady=(4, 0))

    def calcular(self):
        m = self.meta
        fila, fuera = {}, []
        try:
            for col in m["columnas"]:
                if col in CATEGORICOS:
                    fila[col] = self.vars[col].get()
                    continue
                etiqueta, convertir = NUMERICOS[col]
                v = float(self.vars[col].get().replace(",", ""))
                if col in DEBE_SER_POSITIVO and v <= 0:
                    raise ValueError(f"'{etiqueta}' debe ser mayor que 0.")
                lo, hi = m["rangos"][col]
                if col != "AÑO" and not (lo <= v <= hi):
                    fuera.append(etiqueta)
                fila[col] = convertir(v)
        except ValueError as e:
            texto = str(e) if "debe ser" in str(e) else "Revisa que los campos numéricos tengan un número válido."
            messagebox.showerror("Dato no válido", texto)
            return

        df = pd.DataFrame([fila], columns=m["columnas"])
        pred = max(0.0, float(self.modelo.predict(df)[0]))
        rmse = m["rmse_prueba"]
        self.resultado.config(text=f"{pred:.2f} t/ha")
        texto = f"Rango aproximado: {max(0.0, pred - rmse):.2f} a {pred + rmse:.2f} t/ha (error típico en prueba: ±{rmse:.2f})"
        if fuera:
            texto += "\nAviso: valor fuera del rango de los datos de entrenamiento en: " + ", ".join(fuera)
        self.detalle.config(text=texto)


if __name__ == "__main__":
    App().mainloop()
