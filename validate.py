import pandas as pd
from sdv.metadata import SingleTableMetadata
from sdv.evaluation.single_table import evaluate_quality
from sdv.evaluation.single_table import get_column_plot

# 1. CARGAR LOS DOS ARCHIVOS
print("📂 Cargando datos para auditar...")
real_data = pd.read_csv('creditcard.csv').sample(1000) 
synthetic_data = pd.read_csv('datos_sinteticos.csv')

# --- PASO NUEVO: ENSEÑARLE LA ESTRUCTURA ---
print("🧠 Analizando la estructura de los datos...")
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(real_data)
# -------------------------------------------

# 2. CALCULAR PUNTUACIÓN DE CALIDAD
print("⚖️  Calculando similitud matemática...")
quality_report = evaluate_quality(
    real_data,
    synthetic_data,
    metadata=metadata  # <--- ¡AQUÍ ESTABA EL FALLO! Ahora le pasamos la info real
)

# 3. GENERAR GRÁFICA VISUAL
print("📊 Generando gráfica comparativa del dinero ('Amount')...")
fig = get_column_plot(
    real_data=real_data,
    synthetic_data=synthetic_data,
    column_name='Amount',
    metadata=metadata # <--- Aquí también se lo pasamos
)

# 4. GUARDAR EL REPORTE
fig.write_html("reporte_visual.html")

print("------------------------------------------------")
print(f"✅ ¡Auditoría completada!")
print(f"-> Tu reporte visual está en: reporte_visual.html")
print("------------------------------------------------")