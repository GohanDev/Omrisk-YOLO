from ultralytics import YOLO  # Biblioteca YOLO da Ultralytics
import cv2
import numpy as np
from typing import List, Dict, Any, Optional


class YoloDetector:
    """
    Classe wrapper para o detector YOLO.
    Encapsula o carregamento do modelo, inferência, desenho de deteções e extração de informações.
    """
    
    def __init__(self, model_path: str = 'models/yolov8n.pt', 
                 confidence: float = 0.5, device: str = 'cpu'):
        """
        Inicializa o detector YOLO.

        Args:
            model_path: Caminho para o ficheiro do modelo YOLO (.pt)
            confidence: Limiar de confiança para deteções (0.0 a 1.0)
            device: Dispositivo para inferência - 'cpu' ou 'cuda' (GPU)
        """
        self.model_path = model_path
        self.confidence = confidence
        self.device = device
        
        # Carrega o modelo YOLO
        self.model = YOLO(model_path)
        
        # Move o modelo para o dispositivo especificado (CPU ou GPU)
        self.model.to(device)
        
    def detect(self, frame: np.ndarray, imgsz: int = 640) -> Any:
        """
        Executa a deteção de objetos no frame.

        Args:
            frame: Imagem de entrada (array NumPy)
            imgsz: Tamanho da imagem de entrada para o modelo (redimensiona para este valor)

        Returns:
            Any: Resultados da deteção do YOLO (objeto Results)
        """
        # Executa a inferência com os parâmetros definidos
        return self.model(frame, conf=self.confidence, imgsz=imgsz, device=self.device)[0]
    
    def draw(self, results: Any) -> np.ndarray:
        """
        Desenha as deteções (bounding boxes, classes, confianças) no frame.

        Args:
            results: Resultados da deteção do YOLO

        Returns:
            np.ndarray: Frame anotado com as deteções
        """
        # O método plot() desenha as caixas delimitadoras e as etiquetas
        return results.plot()
    
    def get_detection_info(self, results: Any) -> List[Dict]:
        """
        Extrai informações detalhadas das deteções.

        Args:
            results: Resultados da deteção do YOLO

        Returns:
            List[Dict]: Lista de dicionários, cada um com informações de uma deteção
                         (class_id, class_name, confidence, bbox)
        """
        detections = []  # Lista para armazenar as deteções
        
        # Verifica se existem caixas delimitadoras (boxes)
        if results.boxes is not None:
            boxes = results.boxes  # Obtém as caixas
            
            # Itera sobre cada caixa detetada
            for box in boxes:
                detection = {
                    'class_id': int(box.cls[0]),                          # ID da classe
                    'class_name': results.names[int(box.cls[0])],         # Nome da classe
                    'confidence': float(box.conf[0]),                     # Nível de confiança
                    'bbox': box.xyxy[0].tolist()                          # Coordenadas da caixa [x1, y1, x2, y2]
                }
                detections.append(detection)  # Adiciona à lista
        
        return detections
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Obtém informações sobre o modelo carregado.

        Returns:
            Dict[str, Any]: Dicionário com informações do modelo
                              (caminho, confiança, dispositivo, número de classes, nomes das classes)
        """
        return {
            'model_path': self.model_path,                                # Caminho do modelo
            'confidence': self.confidence,                               # Limiar de confiança
            'device': self.device,                                      # Dispositivo (CPU/GPU)
            'num_classes': len(self.model.names) if hasattr(self.model, 'names') else 0,  # Número de classes
            'class_names': list(self.model.names.values()) if hasattr(self.model, 'names') else []  # Nomes das classes
        }