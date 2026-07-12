import asyncio
import websockets
import json
import ssl
import cv2

from app.utils.image import hex_to_frame
from app.yolo.detector import YoloDetector

# URL do servidor WebSocket (substituir pelo IP correto)
WS_URL = 'wss://192.168.1.80:3001'  # ALTERAR ISTO


class WSClient:
    """
    Cliente WebSocket simples para receção de frames e classificação YOLO.
    Esta é uma versão básica que apenas solicita frames, processa e exibe.
    NOTA: Esta versão não inclui medição de latência nem métricas avançadas.
    Para funcionalidades completas, usar o OpenCVClient em run.py.
    """
    
    def __init__(self):
        """
        Inicializa o cliente WebSocket.
        """
        # Inicializa o detector YOLO (usa configurações padrão)
        self.detector = YoloDetector()
        
        # Cria um contexto SSL não verificado (aceita certificados autoassinados)
        self.ssl = ssl._create_unverified_context()

    async def loop(self):
        """
        Loop principal do cliente WebSocket.
        Estabelece a conexão e entra num ciclo contínuo de pedido/receção/processamento.
        """
        # ============================================================
        # CONEXÃO AO SERVIDOR
        # ============================================================
        # Estabelece a conexão WebSocket com SSL (WSS)
        async with websockets.connect(WS_URL, ssl=self.ssl) as ws:
            print('Ligado ao servidor')
            
            # ============================================================
            # RECEÇÃO DA MENSAGEM DE BOAS-VINDAS
            # ============================================================
            # Aguarda a mensagem de boas-vindas do servidor
            await ws.recv()
            
            # ============================================================
            # LOOP PRINCIPAL DE SOLICITAÇÃO E PROCESSAMENTO
            # ============================================================
            while True:
                # ============================================================
                # 1. ENVIO DO PEDIDO DE FRAME
                # ============================================================
                # Envia um pedido de frame ao servidor
                await ws.send(json.dumps({'type': 'request_frame'}))
                
                # ============================================================
                # 2. RECEÇÃO DA RESPOSTA
                # ============================================================
                # Aguarda e descodifica a resposta JSON
                data = json.loads(await ws.recv())
                
                # ============================================================
                # 3. VERIFICAÇÃO DOS DADOS
                # ============================================================
                # Se não houver dados de imagem, salta para o próximo ciclo
                if 'image_data' not in data:
                    continue
                
                # ============================================================
                # 4. DESCODIFICAÇÃO DA IMAGEM
                # ============================================================
                # Converte o hexadecimal para um frame OpenCV
                frame = hex_to_frame(data['image_data'])
                
                # Se a descodificação falhou, salta para o próximo ciclo
                if frame is None:
                    continue
                
                # ============================================================
                # 5. INFERÊNCIA YOLO
                # ============================================================
                # Executa a deteção de objetos no frame
                results = self.detector.detect(frame)
                
                # ============================================================
                # 6. DESENHO DOS RESULTADOS
                # ============================================================
                # Desenha as bounding boxes e etiquetas no frame
                annotated = self.detector.draw(results)
                
                # ============================================================
                # 7. EXIBIÇÃO
                # ============================================================
                # Mostra o frame classificado numa janela OpenCV
                cv2.imshow('YOLO', annotated)
                
                # ============================================================
                # 8. VERIFICAÇÃO DA TECLA DE SAÍDA
                # ============================================================
                # Sai do loop se a tecla ESC (27) for pressionada
                if cv2.waitKey(1) == 27:
                    break

    def run(self):
        """
        Método público para executar o cliente.
        """
        # Executa o loop assíncrono
        asyncio.run(self.loop())