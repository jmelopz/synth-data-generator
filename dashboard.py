import streamlit as st
import pandas as pd
import plotly.io as pio
from sdv.metadata import SingleTableMetadata
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.evaluation.single_table import evaluate_quality, get_column_plot

# 1. CONFIGURACIÓN DE PÁGINA
st.set_page_config(page_title="Generador Synth", page_icon="🕵️‍♂️", layout="wide")

st.title("🕵️‍♂️ Generador de Datos Sintéticos & Auditoría")
st.markdown("""
Sube un CSV con datos sensibles. La IA aprenderá sus patrones y generará nuevos datos **matemáticamente idénticos** pero anónimos.
""")

# 2. SUBIR ARCHIVO
uploaded_file = st.file_uploader("Arrastra tu CSV aquí", type=["csv"])

if uploaded_file is not None:
    # Cargar datos
    real_data = pd.read_csv(uploaded_file)
    
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"📂 Filas originales: {len(real_data)}")
    with col2:
        st.info(f"📊 Columnas detectadas: {len(real_data.columns)}")

    # 3. BOTÓN DE ACCIÓN
    if st.button("🚀 Generar y Auditar Calidad", type="primary"):
        
        # BARRA DE PROGRESO
        progress_text = "Iniciando motor de IA..."
        my_bar = st.progress(0, text=progress_text)

        try:
            # --- FASE 1: OPTIMIZACIÓN INTELIGENTE (ESTRATIFICADA) ---
            # Objetivo: Crear una muestra pequeña (2000 filas) pero rica en información.
            
            if len(real_data) > 2000:
                # 1. Separamos los casos normales de los fraudes (o casos raros)
                # En tu dataset la columna que dice si es fraude es 'Class'
                if 'Class' in real_data.columns:
                    fraud_data = real_data[real_data['Class'] == 1]
                    normal_data = real_data[real_data['Class'] == 0]
                    
                    # 2. Cogemos TODOS los fraudes (son pocos, valen oro)
                    # Y rellenamos el resto con normales hasta llegar a 2000
                    n_frauds = len(fraud_data)
                    n_normal = 2000 - n_frauds
                    
                    # Muestra aleatoria de los normales
                    normal_sample = normal_data.sample(n_normal)
                    
                    # 3. Juntamos y mezclamos (shuffle)
                    training_data = pd.concat([fraud_data, normal_sample]).sample(frac=1)
                    
                    st.warning(f"⚠️ Archivo grande. Hemos creado una muestra inteligente: {n_frauds} fraudes reales + {n_normal} transacciones normales.")
                else:
                    # Si no hay columna Class, hacemos aleatorio puro
                    training_data = real_data.sample(2000)
                    st.warning("⚠️ Usando muestreo aleatorio simple (2.000 filas).")
            else:
                training_data = real_data
            # -------------------------------------------------
            
            # --- FASE 2: ENTRENAMIENTO ---
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(training_data)
            
            synthesizer = GaussianCopulaSynthesizer(metadata)
            synthesizer.fit(training_data)
            
            my_bar.progress(60, text="✨ Creando datos nuevos...")
            
            # --- FASE 3: GENERACIÓN ---
            synthetic_data = synthesizer.sample(num_rows=2000)
            
            my_bar.progress(80, text="⚖️  Auditando calidad de los datos...")

            # --- FASE 4: AUDITORÍA (LO NUEVO) ---
            # Comparamos la muestra real vs la sintética
            quality_report = evaluate_quality(
                training_data, 
                synthetic_data, 
                metadata=metadata
            )
            score = quality_report.get_score() * 100 # Convertir a porcentaje

            my_bar.progress(100, text="✅ ¡Proceso terminado!")
            st.balloons()

            # --- MOSTRAR RESULTADOS ---
            st.divider()
            
            # A. El "Score" (Tu prueba de calidad)
            st.subheader("🏆 Veredicto del Auditor")
            
            col_score, col_graph = st.columns([1, 2])
            
            with col_score:
                # Mostramos la nota en grande
                st.metric(label="Similitud Matemática", value=f"{score:.2f}%")
                if score > 80:
                    st.success("¡Calidad Excelente! Estos datos son seguros para usar en Analytics.")
                elif score > 60:
                    st.warning("Calidad Media. Útiles para pruebas funcionales.")
                else:
                    st.error("Calidad Baja. Necesitas más datos de entrenamiento.")

            with col_graph:
                # B. La Gráfica Visual
                st.write("comparativa visual de la columna 'Amount' (Dinero):")
                # Buscamos una columna numérica interesante para graficar
                # (Si 'Amount' existe la usa, si no, usa la última columna numérica)
                target_col = 'Amount' if 'Amount' in real_data.columns else real_data.select_dtypes(include='number').columns[-1]
                
                fig = get_column_plot(
                    real_data=training_data,
                    synthetic_data=synthetic_data,
                    column_name=target_col,
                    metadata=metadata
                )
                st.plotly_chart(fig, use_container_width=True)

            # --- ZONA DE SEGURIDAD: DETECTOR DE PLAGIO ---
            st.divider()
            st.subheader("🛡️ Test de Privacidad (Detector de Duplicados)")
            
            # Usamos Pandas para buscar filas que sean EXACTAMENTE iguales en ambos lados
            # Nota: Esto compara todas las columnas.
            duplicates = pd.merge(training_data, synthetic_data, how='inner')
            
            num_duplicates = len(duplicates)
            
            col_priv1, col_priv2 = st.columns(2)
            
            with col_priv1:
                st.metric("Filas idénticas a la realidad", value=num_duplicates)
            
            with col_priv2:
                if num_duplicates == 0:
                    st.success("✅ ¡Perfecto! Ninguna fila real ha sido copiada. Los datos son 100% nuevos.")
                else:
                    st.warning(f"⚠️ Atención: Se han generado {num_duplicates} filas idénticas por azar.")
                    st.write("Esto puede pasar si los datos son muy simples (ej: pocas opciones).")

            # C. Tabla y Descarga
            st.divider()
            st.subheader("📥 Descarga tus datos")
            st.dataframe(synthetic_data.head())
            
            csv = synthetic_data.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Descargar CSV Sintético",
                data=csv,
                file_name="datos_sinteticos_auditados.csv",
                mime="text/csv",
            )

        except Exception as e:
            st.error(f"Ocurrió un error: {e}")