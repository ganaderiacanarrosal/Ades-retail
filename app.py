# ==============================================================================
# CRISP-DM FASE 6: DESPLIEGUE - DASHBOARD INTERACTIVO Y SIMULADOR DE INFERENCIA
# ==============================================================================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

# Configuración estructural y estética de la interfaz de usuario
st.set_page_config(
    page_title="AndesRetail — Inteligencia Comercial", 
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

# Carga e inicialización de la persistencia de datos y modelos del negocio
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
    st.error("❌ Archivos .joblib o base de datos no encontrados. Por favor ejecuta primero el script de entrenamiento.")
    st.stop()

# ==============================================================================
# BARRA LATERAL (FILTROS GLOBALES)
# ==============================================================================
st.sidebar.title("🎛️ Filtros Globales")
st.sidebar.markdown("Aplica filtros dinámicos sobre las pestañas analíticas.")

segmento_filter = st.sidebar.multiselect("Segmento / Clúster", options=df['Segmento_Negocio'].unique(), default=df['Segmento_Negocio'].unique())
pais_filter = st.sidebar.multiselect("País", options=df['Pais'].unique(), default=df['Pais'].unique())
cat_filter = st.sidebar.multiselect("Categoría Favorita", options=df['Categoria_Favorita'].unique(), default=df['Categoria_Favorita'].unique())
canal_filter = st.sidebar.multiselect("Canal Principal", options=df['Canal_Principal'].unique(), default=df['Canal_Principal'].unique())

gasto_range = st.sidebar.slider("Gasto Total (USD)", float(df['Gasto_Total_USD'].min()), float(df['Gasto_Total_USD'].max()), (float(df['Gasto_Total_USD'].min()), float(df['Gasto_Total_USD'].max())))
rec_range = st.sidebar.slider("Recencia (Días)", int(df['Recencia_Dias'].min()), int(df['Recencia_Dias'].max()), (int(df['Recencia_Dias'].min()), int(df['Recencia_Dias'].max())))

df_filtered = df[
    (df['Segmento_Negocio'].isin(segmento_filter)) &
    (df['Pais'].isin(pais_filter)) &
    (df['Categoria_Favorita'].isin(cat_filter)) &
    (df['Canal_Principal'].isin(canal_filter)) &
    (df['Gasto_Total_USD'].between(gasto_range[0], gasto_range[1])) &
    (df['Recencia_Dias'].between(rec_range[0], rec_range[1]))
]

csv_bytes = df_filtered.to_csv(index=False).encode('utf-8')
st.sidebar.download_button(label="📥 Descargar Base Filtrada (CSV)", data=csv_bytes, file_name="andes_retail_filtrado.csv", mime="text/csv")

# ==============================================================================
# MARCO PRINCIPAL DE LA APLICACIÓN
# ==============================================================================
st.markdown('<h1 style="color:#1E88E5;">🛍️ AndesRetail — Inteligencia Comercial</h1>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📊 1. Resumen Ejecutivo y KPIs", "🔍 2. Exploración Visual de Clústeres", "🧬 3. Simulador de Nuevos Clientes"])

# --- PESTAÑA 1: RESUMEN EJECUTIVO Y KPIS ---
with tab1:
    st.subheader("📌 Métricas de la Cartera Filtrada")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    total_sel = len(df_filtered)
    pct_global = (total_sel / len(df)) * 100 if len(df) > 0 else 0
    
    col1.metric("Clientes Seleccionados", f"{total_sel:,}", f"{pct_global:.1f}% del total")
    col2.metric("Gasto Promedio (USD)", f"${df_filtered['Gasto_Total_USD'].mean():,.2f}" if total_sel > 0 else "$0.00")
    col3.metric("Recencia Media", f"{df_filtered['Recencia_Dias'].mean():.1f} días" if total_sel > 0 else "0 días")
    col4.metric("Satisfacción Promedio", f"{df_filtered['Puntaje_Satisfaccion'].mean():.2f} / 5.0" if total_sel > 0 else "0.0")
    col5.metric("Ingresos Acumulados", f"${df_filtered['Gasto_Total_USD'].sum():,.2f}" if total_sel > 0 else "$0.00")
    
    st.markdown("---")
    st.subheader("📋 Tabla Comparativa Estratégica")
    if total_sel > 0:
        summary_df = df_filtered.groupby('Segmento_Negocio').agg(
            Clientes=('CustomerID', 'count'),
            Gasto_Prom_USD=('Gasto_Total_USD', 'mean'),
            Frecuencia=('Frecuencia_Compras', 'mean'),
            Recencia_Días=('Recencia_Dias', 'mean'),
            Satisfacción=('Puntaje_Satisfaccion', 'mean')
        ).reset_index()
        
        summary_df['% Clientes'] = (summary_df['Clientes'] / summary_df['Clientes'].sum() * 100).map("{:.1f}%".format)
        summary_df['Descripción del Perfil'] = summary_df['Segmento_Negocio'].map(lambda x: ESTRATEGIA_NEGOCIO[x]['desc'])
        summary_df['Estrategia Recomendada'] = summary_df['Segmento_Negocio'].map(lambda x: ESTRATEGIA_NEGOCIO[x]['oferta'])
        
        summary_df['Gasto_Prom_USD'] = summary_df['Gasto_Prom_USD'].map("${:,.2f}".format)
        summary_df['Frecuencia'] = summary_df['Frecuencia'].map("{:.1f}".format)
        summary_df['Recencia_Días'] = summary_df['Recencia_Días'].map("{:.1f}".format)
        summary_df['Satisfacción'] = summary_df['Satisfacción'].map("{:.2f}".format)
        
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
    else:
        st.warning("No hay registros que coincidan con los filtros seleccionados.")

    st.markdown("---")
    st.subheader("🌏 Distribución Comercial por País")
    if total_sel > 0:
        fig_bar = px.bar(df_filtered, x="Pais", y="Gasto_Total_USD", color="Segmento_Negocio", barmode="group", template="plotly_dark", title="Ingresos Totales por Región y Segmento")
        st.plotly_chart(fig_bar, use_container_width=True)

# --- PESTAÑA 2: GRÁFICOS INTERACTIVOS ---
with tab2:
    st.subheader("🌌 Ejes de Dispersión Dinámicos")
    col_x, col_y = st.columns(2)
    with col_x:
        ejex = st.selectbox("Eje Horizontal (X)", options=FEATURES_CLUSTERING, index=3)
    with col_y:
        ejey = st.selectbox("Eje Vertical (Y)", options=FEATURES_CLUSTERING, index=2)
        
    if total_sel > 0:
        fig_scat = px.scatter(df_filtered, x=ejex, y=ejey, color="Segmento_Negocio", template="plotly_dark", title=f"Visualización: {ejex} vs {ejey}", hover_data=['CustomerID', 'Pais'])
        st.plotly_chart(fig_scat, use_container_width=True)

# --- PESTAÑA 3: FORMULARIO DE INFERENCIA ---
with tab3:
    st.subheader("🧬 Clasificación Instantánea de Nuevos Clientes")
    with st.form("form_predict"):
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
            
        btn_predict = st.form_submit_button("🧬 Predecir Segmento")
        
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
