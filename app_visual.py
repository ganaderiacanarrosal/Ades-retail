# ==============================================================================
# CRISP-DM FASE 6: DESPLIEGUE - APLICACIÓN INDEPENDIENTE DE EXPLORACIÓN VISUAL
# ==============================================================================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

# Configuración estructural de la interfaz de usuario
st.set_page_config(
    page_title="AndesRetail — Exploración Visual de Clústeres", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# Definición global de características para los selectores de los ejes
FEATURES_CLUSTERING = [
    'Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 
    'Gasto_Total_USD', 'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion'
]

# Carga de la base de datos etiquetada desde la raíz del repositorio
@st.cache_data
def load_data():
    return pd.read_csv('andes_retail_etiquetado.csv')

try:
    df = load_data()
    cluster_mapping = joblib.load('cluster_mapping.joblib')
except FileNotFoundError:
    st.error("❌ Error: Faltan archivos en la raíz de tu repositorio de GitHub. Asegúrate de tener 'andes_retail_etiquetado.csv' y 'cluster_mapping.joblib'.")
    st.stop()

# ==============================================================================
# BARRA LATERAL (FILTROS GLOBALES EXCLUSIVOS PARA ANÁLISIS DE DISPERSIÓN)
# ==============================================================================
st.sidebar.title("🎛️ Filtros de Cartera")
st.sidebar.markdown("Segmenta la población antes de graficar el espacio dimensional.")

segmento_filter = st.sidebar.multiselect("Segmento / Clúster", options=df['Segmento_Negocio'].unique(), default=df['Segmento_Negocio'].unique())
pais_filter = st.sidebar.multiselect("País", options=df['Pais'].unique(), default=df['Pais'].unique())
cat_filter = st.sidebar.multiselect("Categoría Favorita", options=df['Categoria_Favorita'].unique(), default=df['Categoria_Favorita'].unique())

# Aplicación del filtrado dinámico
df_filtered = df[
    (df['Segmento_Negocio'].isin(segmento_filter)) &
    (df['Pais'].isin(pais_filter)) &
    (df['Categoria_Favorita'].isin(cat_filter))
]

# ==============================================================================
# CUERPO PRINCIPAL DE LA APLICACIÓN VISUAL
# ==============================================================================
st.markdown('<h1 style="color:#00E676;">🔍 AndesRetail — Exploración de Clústeres</h1>', unsafe_allow_html=True)
st.markdown("Herramienta avanzada interactiva para el análisis geométrico y espacial de los segmentos RFM encontrados.")

st.markdown("---")

# Selectores dinámicos para los ejes X e Y del gráfico de dispersión
col_x, col_y = st.columns(2)
with col_x:
    ejex = st.selectbox("📊 Selecciona la métrica para el Eje Horizontal (X)", options=FEATURES_CLUSTERING, index=3)
with col_y:
    ejey = st.selectbox("📈 Selecciona la métrica para el Eje Vertical (Y)", options=FEATURES_CLUSTERING, index=2)

st.markdown("### 🌌 Espacio Dimensional Resultante")

if len(df_filtered) > 0:
    fig_scat = px.scatter(
        df_filtered, 
        x=ejex, 
        y=ejey, 
        color="Segmento_Negocio", 
        template="plotly_dark", 
        hover_data=['CustomerID', 'Pais', 'Canal_Principal', 'Puntaje_Satisfaccion'],
        labels={ejex: f"{ejex.replace('_', ' ')}", ejey: f"{ejey.replace('_', ' ')}"},
        color_discrete_sequence=px.colors.qualitative.Safe
    )
    
    fig_scat.update_layout(
        legend_title_text='Segmento Comercial',
        font=dict(size=12),
        margin=dict(l=40, r=40, t=40, b=40)
    )
    
    st.plotly_chart(fig_scat, use_container_width=True)
    
    st.markdown("---")
    st.subheader("📑 Vista previa de los datos filtrados en este espacio")
    st.dataframe(df_filtered[['CustomerID', 'Pais', 'Segmento_Negocio', ejex, ejey]], use_container_width=True, hide_index=True)
else:
    st.warning("⚠️ No hay suficientes registros bajo los filtros actuales de la barra lateral para renderizar la dispersión geométrica.")
