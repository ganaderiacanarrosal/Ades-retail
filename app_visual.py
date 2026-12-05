# ==============================================================================
# CRISP-DM FASE 6: DESPLIEGUE - APLICACIÓN DE EXPLORACIÓN VISUAL Y CLASIFICACIÓN
# ==============================================================================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

# Configuración estructural de la interfaz de usuario
st.set_page_config(
    page_title="AndesRetail — Exploración y Clasificación", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# Definición global de características para blindar el flujo de datos
FEATURES_CLUSTERING = [
    'Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 
    'Gasto_Total_USD', 'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion'
]

# Diccionario estratégico de perfiles de negocio para AndesRetail
ESTRATEGIA_NEGOCIO = {
    'Campeones VIP': {
        'desc': 'Clientes de mayor antigüedad (~29 meses), alta frecuencia de compra, gasto robusto y máxima satisfacción.',
        'oferta': 'Acceso prioritario a lanzamientos, multiplicador de puntos VIP y canales de atención preferencial.'
    },
    'Clientes Leales Activos': {
        'desc': 'Núcleo recurrente de la plataforma (~15 meses), compras frecuentes de ticket medio estable y buena satisfacción.',
        'oferta': 'Paquetes de suscripción de envíos gratuitos anuales y cupones de descuento personalizados cruzados.'
    },
    'Nuevos / Prometedores': {
        'desc': 'Clientes de incorporación reciente (<5 meses), con pocos pedidos registrados pero alto potencial de conversión.',
        'oferta': 'Campañas de bienvenida tipo "Nurturing", descuentos escalonados automáticos en su segunda compra.'
    },
    'En Riesgo / Inactivos': {
        'desc': 'Clientes con historial valioso pero alta recencia sin compras (>150 días) o puntajes de satisfacción bajos.',
        'oferta': 'Estrategia de reactivación agresiva: Cupón directo "Te extrañamos" y encuestas cortas de servicio.'
    }
}

# Carga de la base de datos etiquetada desde la raíz del repositorio
@st.cache_data
def load_data():
    return pd.read_csv('andes_retail_etiquetado.csv')

try:
    df = load_data()
    yeo_transformer = joblib.load('yeo_transformer.joblib')
    scaler = joblib.load('scaler.joblib')
    kmeans = joblib.load('kmeans_model.joblib')
    cluster_mapping = joblib.load('cluster_mapping.joblib')
except FileNotFoundError:
    st.error("❌ Error: Faltan archivos en la raíz de tu repositorio de GitHub. Asegúrate de tener 'andes_retail_etiquetado.csv' y los objetos '.joblib'.")
    st.stop()

# ==============================================================================
# BARRA LATERAL (FILTROS GLOBALES)
# ==============================================================================
st.sidebar.title("🎛️ Filtros de Cartera")
st.sidebar.markdown("Segmenta la población antes de analizar el espacio dimensional.")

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
# CUERPO PRINCIPAL DE LA APLICACIÓN
# ==============================================================================
st.markdown('<h1 style="color:#00E676;">🔍 AndesRetail — Exploración y Modelado</h1>', unsafe_allow_html=True)

# Creación de las dos pestañas solicitadas
tab1, tab2 = st.tabs(["🌌 1. Exploración Visual de Clústeres", "🧬 2. Clasificación de Nuevos Clientes"])

# --- PESTAÑA 1: EXPLORACIÓN VISUAL ---
with tab1:
    st.subheader("🌌 Análisis Geométrico de Dispersión")
    
    col_x, col_y = st.columns(2)
    with col_x:
        ejex = st.selectbox("📊 Selecciona la métrica para el Eje Horizontal (X)", options=FEATURES_CLUSTERING, index=3)
    with col_y:
        ejey = st.selectbox("📈 Selecciona la métrica para el Eje Vertical (Y)", options=FEATURES_CLUSTERING, index=2)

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
        st.subheader("📑 Vista previa de los datos en este espacio")
        st.dataframe(df_filtered[['CustomerID', 'Pais', 'Segmento_Negocio', ejex, ejey]], use_container_width=True, hide_index=True)
    else:
        st.warning("⚠️ No hay suficientes registros bajo los filtros actuales de la barra lateral.")

# --- PESTAÑA 2: CLASIFICACIÓN DE NUEVOS CLIENTES ---
with tab2:
    st.subheader("🧬 Formulario de Inferencia en Tiempo Real")
    st.markdown("Introduce las métricas del nuevo cliente para determinar su segmento utilizando los transformadores y el modelo K-Means entrenado.")

    with st.form("form_predict_visual"):
        c1, c2, c3 = st.columns(3)
        with c1:
            in_antiguedad = st.number_input("Antigüedad (Meses)", min_value=0, max_value=120, value=12)
            in_recencia = st.number_input("Recencia (Días sin comprar)", min_value=0, max_value=365, value=30)
        with c2:
            in_frecuencia = st.number_input("Frecuencia (Total Compras)", min_value=1, max_value=100, value=6)
            in_gasto = st.number_input("Gasto Acumulado (USD)", min_value=1.0, max_value=50000.0, value=400.0)
        with c3:
            in_articulos = st.number_input("Artículos por Orden (Promedio)", min_value=1.0, max_value=30.0, value=2.0, step=0.1)
            in_descuento = st.slider("Descuento Promedio (%)", min_value=0.0, max_value=100.0, value=10.0)
            in_satisfaccion = st.slider("Puntaje de Satisfacción", min_value=1.0, max_value=5.0, value=4.0, step=0.1)
            
        btn_predict = st.form_submit_button("🧬 Clasificar Cliente")
        
    if btn_predict:
        input_data = np.array([[in_antiguedad, in_recencia, in_frecuencia, in_gasto, in_articulos, in_descuento, in_satisfaccion]])
        input_df = pd.DataFrame(input_data, columns=FEATURES_CLUSTERING)
        
        transformed_val = yeo_transformer.transform(input_df)
        scaled_val = scaler.transform(transformed_val)
        
        cluster_id = kmeans.predict(scaled_val)[0]
        seg_name = cluster_mapping[cluster_id]
        
        st.markdown("---")
        st.success(f"### El cliente pertenece al segmento: **{seg_name}**")
        
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.info(f"**Descripción del Perfil:**\n{ESTRATEGIA_NEGOCIO[seg_name]['desc']}")
        with res_col2:
            st.warning(f"**Acción Comercial Sugerida:**\n{ESTRATEGIA_NEGOCIO[seg_name]['oferta']}")
