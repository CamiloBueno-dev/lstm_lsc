import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json
import numpy as np
import base64
import google.generativeai as genai
# Asegúrate de que este archivo esté en el mismo directorio
from mediapipe_utils import video_to_keypoints_sequence

# ========================= CONFIG DE MODELO Y GEMINI =========================
# Llamar API de gemini
genai.configure(api_key="AIzaSyD9Gaom3Hg4ElasoiwGqStiP9RiTJrduFk") 
gemini = genai.GenerativeModel("gemini-2.5-flash")

# Carga el archivo de etiquetas
try:
    with open("label_map.json") as f:
        # Asumiendo que classes.json tiene el formato {indice: "GLOSA"}
        idx2glosa = {int(k): v for k, v in json.load(f).items()}
except FileNotFoundError:
    raise Exception("El archivo de etiquetas no se encontró. Asegúrate de que esté en el directorio de la API.")


# Carga del modelo Keras (.keras)
try:
    # Carga el modelo Keras/TensorFlow
    model = tf.keras.models.load_model("lsc_model.keras") # Reemplaza con el nombre de tu archivo .keras
    print("✅ Modelo Keras/TensorFlow cargado correctamente.")
except Exception as e:
    raise Exception(f"Error al cargar el modelo Keras: {e}. Asegúrate de que 'lsc_model.keras' existe.")

# ========================= FUNCIONES ESPECÍFICAS =========================

def predict_sequence(keypoints_seq: np.ndarray):
    """
    Realiza la predicción usando el modelo Keras/TensorFlow.
    Args:
        keypoints_seq: numpy array de shape (30, 1629)
    Returns:
        Lista de tuplas [(glosa, confianza), ...]
    """
    # El modelo Keras espera un batch: (1, 30, 1629)
    input_tensor = np.expand_dims(keypoints_seq, axis=0).astype(np.float32)
    
    # Uso del método .predict() de Keras
    # predictions es un numpy array de shape (1, num_classes) con los logits/probabilidades
    # Keras .predict() para modelos cargados devuelve directamente las salidas del modelo.
    # Si el modelo termina con Softmax, ya serán probabilidades. Si no, aplica Softmax.
    
    logits = model.predict(input_tensor, verbose=0) 
    probs = tf.nn.softmax(logits).numpy()[0] # Obtiene el array de probabilidades (41,)
    
    # Obtener el top 3
    top_indices = np.argsort(probs)[::-1][:3] # Índices de mayor a menor
    
    results = []
    for idx in top_indices:
        glosa = idx2glosa[idx]
        confidence = probs[idx]
        results.append((glosa, float(confidence)))
        
    return results

def gemini_postprocess(glosas):
    """
    Función que permanece igual, usando Gemini para formar la frase.
    """
    prompt = f"""Convierte esta secuencia de glosas en Lengua de Señas Colombiana (LSC) a una frase natural y correcta en español.
Solo responde la frase final, sin explicaciones ni glosas.

Ejemplos:
HOLA YO IR CASA → Hola, yo voy a casa.
BUENAS-NOCHES TÚ DORMIR YA → Buenas noches, ya te vas a dormir.

Glosas detectadas: {' '.join(glosas)}
Frase natural:"""
    resp = gemini.generate_content(prompt, generation_config={"temperature": 0.2})
    return resp.text.strip().strip('"').strip()

# ========================= FASTAPI =========================
app = FastAPI(title="LSC → Texto (Secuencia Keras + Gemini 2.5 Flash)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class VideoRequest(BaseModel):
    file: str  # Acepta base64 con o sin prefijo data:video/mp4;base64,

@app.get("/")
async def root():
    return {"message": "LSC → Texto con Keras y Gemini 2.5 Flash listo!"}

# Endpoint que acepta JSON con base64
@app.post("/predict")
async def predict(request: VideoRequest):
    try:
        # Lógica de decodificación de base64 y procesamiento con MediaPipe
        
        print("=" * 60)
        print("📥 Nueva solicitud recibida")
        
        base64_str = request.file
        print(f"📊 Longitud base64: {len(base64_str)} caracteres")
        
        if base64_str.startswith('data:'):
            base64_str = base64_str.split(',', 1)[1]
            print("✂️ Prefijo data: eliminado")
        
        video_bytes = base64.b64decode(base64_str)
        print(f"✅ Video decodificado: {len(video_bytes)} bytes")
        
        print("🔄 Procesando video con MediaPipe...")
        # num_frames debe coincidir con el training: 30
        seq = video_to_keypoints_sequence(video_bytes, num_frames=30) 
        
        if seq is None:
            print("❌ Error: video_to_keypoints_sequence retornó None")
            return {
                "error": "No se pudo procesar el video. Verifica que sea un MP4 válido con señas visibles.",
                "success": False
            }

        print(f"✅ Secuencia extraída: shape {seq.shape}")
        
        # Detectar glosas
        print("🔄 Prediciendo glosas con Keras...")
        top3 = predict_sequence(seq)
        glosas = [g for g, c in top3]
        print(f"✅ Glosas detectadas: {glosas}")
        print(f"📊 Confianzas: {[round(c, 3) for _, c in top3]}")

        # Gemini convierte a frase natural
        print("🔄 Generando frase natural con Gemini...")
        frase = gemini_postprocess(glosas)
        print(f"✅ Frase final: {frase}")
        print("=" * 60)

        return {
            "glosas_detectadas": glosas,
            "confianzas": [round(c, 3) for _, c in top3],
            "frase_natural": frase,
            "success": True
        }
        
    except Exception as e:
        print(f"❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return {
            "error": f"Error del servidor: {str(e)}",
            "success": False
        }

# Endpoint que acepta un archivo subido (UploadFile)
@app.post("/predict_file")
async def predict_file(file: UploadFile = File(...)):
    try:
        video_bytes = await file.read()
        seq = video_to_keypoints_sequence(video_bytes, num_frames=30)
        
        if seq is None:
            return {"error": "No se pudo procesar el video", "success": False}

        top3 = predict_sequence(seq) 
        glosas = [g for g, c in top3]
        frase = gemini_postprocess(glosas)

        return {
            "glosas_detectadas": glosas,
            "confianzas": [round(c, 3) for _, c in top3],
            "frase_natural": frase,
            "success": True
        }
    except Exception as e:
        return {"error": f"Error del servidor: {str(e)}", "success": False}