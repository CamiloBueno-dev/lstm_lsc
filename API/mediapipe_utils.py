import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os

mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh

hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
pose = mp_pose.Pose(static_image_mode=False,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                  refine_landmarks=True, min_detection_confidence=0.5)

def video_to_keypoints_sequence(video_bytes, num_frames=30):
    """
    Convierte bytes de video a secuencia de keypoints (Pose + Hands + FaceMesh = 1629)
    
    Args:
        video_bytes: bytes del video MP4
        num_frames: número de frames a extraer (default 30)
    
    Returns:
        numpy array de shape (num_frames, 1629) o None si falla
    """
    # ✅ Guarda temporalmente el video en disco
    temp_file = None
    try:
        # Crea archivo temporal
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        temp_file.write(video_bytes)
        temp_file.close()
        
        print(f"📹 Video guardado temporalmente: {temp_file.name}")
        
        # Abre el video con OpenCV
        cap = cv2.VideoCapture(temp_file.name)
        
        if not cap.isOpened():
            print("❌ Error: No se pudo abrir el video con OpenCV.")
            return None
            
        seq = []
        
        # Procesar los frames
        while cap.isOpened() and len(seq) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break

            # MediaPipe requiere RGB
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False

            # --- 1. PROCESAR POSE (99 valores) ---
            p_res = pose.process(image_rgb)
            
            pose_vec = np.zeros(99) # 33 landmarks * 3 coords (x,y,z)
            if p_res.pose_landmarks:
                for i, lm in enumerate(p_res.pose_landmarks.landmark[:33]):
                    offset = i * 3
                    pose_vec[offset:offset+3] = [lm.x, lm.y, lm.z]

            # --- 2. PROCESAR MANOS (126 valores) ---
            h_res = hands.process(image_rgb)
            
            hand_vec = np.zeros(126) # 21 landmarks * 2 manos * 3 coords
            if h_res.multi_hand_landmarks:
                for hi, hand in enumerate(h_res.multi_hand_landmarks[:2]):
                    for i, lm in enumerate(hand.landmark):
                        offset = hi * 63 + i * 3
                        hand_vec[offset:offset+3] = [lm.x, lm.y, lm.z]

            # --- 3. PROCESAR ROSTRO/FACE MESH (1404 valores) ---
            f_res = face_mesh.process(image_rgb) # Nuevo
            
            face_vec = np.zeros(1404) # 468 landmarks * 3 coords
            if f_res.multi_face_landmarks:
                # Solo tomamos el primer rostro detectado (max_num_faces=1)
                face = f_res.multi_face_landmarks[0] 
                for i, lm in enumerate(face.landmark):
                    offset = i * 3
                    # Solo tomamos los primeros 468 landmarks
                    if i < 468: 
                        face_vec[offset:offset+3] = [lm.x, lm.y, lm.z]
            
            # --- CONCATENACIÓN FINAL (99 + 126 + 1404 = 1629) ---
            seq.append(np.concatenate([pose_vec, hand_vec, face_vec])) # Concatenamos el rostro

        cap.release()
        
        print(f"✅ Extraídos {len(seq)} frames")
        
        # Verifica que tengamos exactamente num_frames
        if len(seq) != num_frames:
            print(f"⚠️ Se esperaban {num_frames} frames, se obtuvieron {len(seq)}")
            # Rellena con ceros si faltan frames
            while len(seq) < num_frames:
                # ¡IMPORTANTE! Rellena con el tamaño correcto: 1629
                seq.append(np.zeros(1629)) 
        
        result = np.array(seq)
        print(f"📦 Shape final: {result.shape}")
        
        return result
        
    except Exception as e:
        print(f"❌ Error procesando video: {e}")
        import traceback
        traceback.print_exc()
        return None
        
    finally:
        # Limpia archivo temporal
        if temp_file and os.path.exists(temp_file.name):
            try:
                os.remove(temp_file.name)
            except:
                pass # Ignora si el archivo ya fue eliminado