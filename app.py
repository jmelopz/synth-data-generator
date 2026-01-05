import pandas as pd
from sdv.metadata import SingleTableMetadata
from sdv.single_table import GaussianCopulaSynthesizer

# 1. CARGAR DATOS
print("⏳ Cargando datos reales...")
# Cargamos solo 1000 filas para que vaya rápido en tu prueba inicial
real_data = pd.read_csv('creditcard.csv').sample(1000)

# 2. ENTENDER LOS DATOS (Metadatos)
print("🧠 Analizando estructura...")
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(real_data)

# 3. ENTRENAR EL MODELO
# Usamos GaussianCopula porque es rápido para empezar. 
# Más adelante usaremos redes neuronales (CTGAN).
print("🤖 Entrenando el sintetizador...")
synthesizer = GaussianCopulaSynthesizer(metadata)
synthesizer.fit(real_data)

# 4. GENERAR DATOS SINTÉTICOS
print("✨ Generando datos falsos...")
synthetic_data = synthesizer.sample(num_rows=500)

# 5. GUARDAR RESULTADO
synthetic_data.to_csv('datos_sinteticos.csv', index=False)
print("✅ ¡Listo! Revisa el archivo 'datos_sinteticos.csv'")
print(synthetic_data.head())