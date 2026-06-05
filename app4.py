import streamlit as st
from sentiment_analysis_spanish import sentiment_analysis

# Instalación necesaria antes de ejecutar el código:
# pip install sentiment-analysis-spanish

# Configuración de la página
st.set_page_config(page_title="Analizador de Sentimientos ES", page_icon="🧠")

st.title("🧠 Analizador de Sentimientos en Español")
st.write("Escribe un comentario abajo para evaluar si su tono es positivo o negativo de forma 100% local.")

# --- Inicializar el modelo (usamos cache para que no se recargue en cada clic) ---
@st.cache_resource
def cargar_modelo():
    return sentiment_analysis.SentimentAnalysisSpanish()

nlp = cargar_modelo()

# --- Entrada de texto ---
texto_usuario = st.text_area(
    "Introduce el texto a analizar:",
    value="¡Me encanta esta aplicación! Es muy fácil de usar y el diseño es fantástico."
)

if st.button("Analizar Sentimiento"):
    if not texto_usuario.strip():
        st.warning("Por favor, escribe algo para poder analizarlo.")
    else:
        with st.spinner("Analizando texto..."):
            # El modelo devuelve una probabilidad de que el texto sea POSITIVO (entre 0 y 1)
            # Cercano a 0 = Muy negativo | Cercano a 1 = Muy positivo
            p_positivo = nlp.sentiment(texto_usuario)
            
        st.subheader("Resultados del Análisis:")
        
        # --- Clasificación según la probabilidad ---
        if p_positivo > 0.6:
            st.success(f"😊 **Sentimiento Positivo** (Confianza: {p_positivo*100:.1f}%)")
        elif p_positivo < 0.4:
            st.error(f"😡 **Sentimiento Negativo** (Confianza: {(1 - p_positivo)*100:.1f}%)")
        else:
            st.info(f"😐 **Sentimiento Neutro / Mixto** (Puntaje medio: {p_positivo:.2f})")
            
        # Desglose educativo
        with st.expander("¿Cómo funciona este puntaje?"):
            st.write(f"El modelo asigna una probabilidad matemática de **{p_positivo:.4f}** al texto.")
            st.write("* Un valor muy cercano a **1.0** significa que el modelo está seguro de que el comentario es positivo.")
            st.write("* Un valor muy cercano a **0.0** significa que está seguro de que es negativo.")