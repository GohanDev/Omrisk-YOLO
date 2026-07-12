"""
Cliente de Classificação YOLO
Este script implementa o cliente de classificação que se conecta ao servidor de streaming,
recebe frames, aplica o modelo YOLO para deteção de objetos e exibe os resultados.
Pode operar em dois modos: janela OpenCV (baixa latência) ou interface Web (acessível via browser).
"""

import asyncio
import threading
import signal
import sys
import time
import cv2
import json
import numpy as np
from collections import deque
from http.server import HTTPServer
from concurrent.futures import ThreadPoolExecutor

from app.ws.client import WSClient
from app.yolo.detector import YoloDetector
from app.web.server import WebDisplayHandler
from app.utils.metrics import SystemMonitor, FPSMonitor, ModelMetrics  # Módulo de métricas

# ============================================================
# VARIÁVEIS GLOBAIS
# ============================================================
web_server = None          # Instância do servidor web (modo UI)
ws_client = None           # Instância do cliente WebSocket
shutdown_event = threading.Event()  # Evento para sinalizar encerramento
frame_queue = deque(maxlen=2)       # Fila de frames para processamento assíncrono
queue_lock = threading.Lock()       # Lock para acesso thread-safe à fila

# Métricas globais (inicializadas posteriormente)
system_monitor = None      # Monitor de CPU/RAM
fps_monitor = None         # Monitor de FPS por etapa
model_metrics = None       # Métricas do modelo YOLO

# ============================================================
# CONFIGURAÇÕES PADRÃO
# ============================================================
DEFAULT_IPS = ['192.168.1.150', '192.168.1.188', '192.168.1.202', '192.168.1.80']  # Lista de IPs para tentar
DEFAULT_PORT = '3001'                     # Porta do servidor WebSocket
DEFAULT_MODEL = 'models/yolo11n.pt'       # Caminho do modelo YOLO
DEFAULT_CONFIDENCE = 0.5                  # Limiar de confiança para deteções
DEFAULT_TARGET_FPS = 30                   # FPS alvo para o cliente


def show_menu():
    """
    Apresenta o menu interativo para o utilizador escolher o modo de visualização.

    Returns:
        str: 'opencv' ou 'web' dependendo da escolha do utilizador
    """
    print("\n" + "="*50)
    print("CLIENTE DE CLASSIFICAÇÃO YOLO")
    print("="*50)
    print("\nComo demonstrar os resultados?")
    print("1. Janela OpenCV (mais rápido, baixa latência)")
    print("2. UI Web (acessível via browser, partilhável)")
    print("3. Sair")
    print("-"*50)
    
    while True:
        try:
            choice = input("Opção (1-3): ").strip()
            if choice == '1':
                return 'opencv'
            elif choice == '2':
                return 'web'
            elif choice == '3':
                print("\nAté à próxima!")
                sys.exit(0)
            else:
                print("Opção inválida. Escolha 1, 2 ou 3.")
        except KeyboardInterrupt:
            print("\n\nAté à próxima!")
            sys.exit(0)
        except Exception as e:
            print(f"Erro: {e}")


def get_server_config():
    """
    Obtém a configuração do servidor WebSocket, testando múltiplos IPs.

    Returns:
        tuple: (ws_url, target_fps) - URL do WebSocket e FPS alvo
    """
    ws_url = None
    connected_ip = None
    
    print("\nA procurar servidor...")
    
    # Testa cada IP da lista
    for ip in DEFAULT_IPS:
        test_url = f"wss://{ip}:{DEFAULT_PORT}"
        print(f"   A testar {test_url}...")
        
        try:
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2)  # Timeout de 2 segundos
            result = sock.connect_ex((ip, int(DEFAULT_PORT)))  # Tenta conectar à porta
            sock.close()
            
            if result == 0:  # Conexão bem-sucedida
                print(f"   Servidor encontrado em {ip}:{DEFAULT_PORT}")
                connected_ip = ip
                ws_url = test_url
                break
            else:
                print(f"   ❌ Sem resposta de {ip}")
        except Exception as e:
            print(f"   ❌ Erro ao testar {ip}: {e}")
    
    if ws_url is None:
        print("\n❌ Nenhum servidor encontrado na lista de IPs!")
        print("   Verifique se o servidor está em execução.")
        print("   IPs testados:")
        for ip in DEFAULT_IPS:
            print(f"   - {ip}:{DEFAULT_PORT}")
        sys.exit(1)  # Sai do programa
    
    print(f"\nA usar servidor: {ws_url}")
    return ws_url, DEFAULT_TARGET_FPS


class OpenCVClient:
    """
    Cliente de visualização OpenCV com medição detalhada de tempos e métricas.
    Este é o modo preferencial por oferecer a menor latência e menor overhead.
    """
    
    def __init__(self, ws_url: str, model_path: str, confidence: float, device: str, target_fps: int = 30):
        """
        Inicializa o cliente OpenCV.

        Args:
            ws_url: URL do servidor WebSocket
            model_path: Caminho para o modelo YOLO
            confidence: Limiar de confiança
            device: Dispositivo para inferência ('cpu' ou 'cuda')
            target_fps: FPS alvo
        """
        self.ws_url = ws_url
        self.detector = YoloDetector(model_path, confidence, device)  # Inicializa o detector
        self.target_fps = target_fps
        self.running = False
        self.total_frames = 0
        
        # ============================================================
        # ARMAZENAMENTO DE TEMPOS (deques com limite de 100 amostras)
        # ============================================================
        self.timings = {
            'request_send': deque(maxlen=100),     # Tempo de envio do pedido
            'response_wait': deque(maxlen=100),    # Tempo de espera pela resposta
            'network_total': deque(maxlen=100),    # Tempo total de rede
            'decode': deque(maxlen=100),           # Tempo de descodificação
            'yolo_total': deque(maxlen=100),       # Tempo total de inferência YOLO
            'yolo_preprocess': deque(maxlen=100),  # Pré-processamento YOLO
            'yolo_inference': deque(maxlen=100),   # Inferência YOLO
            'yolo_postprocess': deque(maxlen=100), # Pós-processamento YOLO
            'draw': deque(maxlen=100),             # Tempo de desenho
            'display': deque(maxlen=100),          # Tempo de exibição
            'total_client': deque(maxlen=100)      # Tempo total do cliente
        }
        
        # Contexto SSL para conexão segura
        self.ssl_context = None
        if ws_url.startswith('wss://'):
            import ssl
            self.ssl_context = ssl._create_unverified_context()
    
    async def run(self):
        """Executa o cliente OpenCV."""
        import websockets
        
        global system_monitor, fps_monitor, model_metrics
        
        print(f"\n🔌 A conectar a {self.ws_url}...")
        
        # ============================================================
        # TENTATIVA DE CONEXÃO (primeiro com SSL, depois sem SSL)
        # ============================================================
        try:
            async with websockets.connect(self.ws_url, ssl=self.ssl_context) as websocket:
                await self._process_stream(websocket)
        except Exception as e:
            print(f"Falha com wss://, a tentar ws://...")
            ws_url_http = self.ws_url.replace('wss://', 'ws://')
            try:
                async with websockets.connect(ws_url_http) as websocket:
                    self.ws_url = ws_url_http
                    await self._process_stream(websocket)
            except Exception as e2:
                print(f"Erro de conexão: {e2}")
    
    async def _process_stream(self, websocket):
        """
        Processa o stream após a conexão estabelecida.
        
        Args:
            websocket: Objeto WebSocket conectado
        """
        global system_monitor, fps_monitor, model_metrics
        
        print("Conectado ao servidor websocket")
        
        # ============================================================
        # INICIALIZAÇÃO DAS MÉTRICAS
        # ============================================================
        system_monitor = SystemMonitor(interval=1.0, max_samples=120)
        system_monitor.start()  # Inicia monitorização de CPU/RAM
        
        fps_monitor = FPSMonitor(window_size=30)  # Monitor de FPS com janela de 30 amostras
        model_metrics = ModelMetrics()  # Métricas do modelo
        
        # Recebe mensagem de boas-vindas
        try:
            welcome = await websocket.recv()
            print(f"{welcome}")
        except:
            pass
        
        self.running = True
        
        # ============================================================
        # CRIAÇÃO DA JANELA OPENCV
        # ============================================================
        cv2.namedWindow('YOLO Classification', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('YOLO Classification', 1280, 720)
        
        print("\nA iniciar a classificação...")
        print("Pressione 'q' ou 'ESC' para sair")
        print("-"*50)
        
        last_print_time = time.time()
        
        # ============================================================
        # LOOP PRINCIPAL DE PROCESSAMENTO
        # ============================================================
        while self.running:
            try:
                # ============================================================
                # 1. REQUEST SEND + RESPONSE WAIT (REDE)
                # ============================================================
                t_request_start = time.perf_counter()
                await websocket.send(json.dumps({'type': 'request_frame'}))  # Envia pedido
                t_request_end = time.perf_counter()
                request_send_ms = (t_request_end - t_request_start) * 1000
                self.timings['request_send'].append(request_send_ms)
                
                t_wait_start = time.perf_counter()
                response = await websocket.recv()  # Aguarda resposta
                t_wait_end = time.perf_counter()
                response_wait_ms = (t_wait_end - t_wait_start) * 1000
                self.timings['response_wait'].append(response_wait_ms)
                
                network_total_ms = request_send_ms + response_wait_ms
                self.timings['network_total'].append(network_total_ms)
                
                data = json.loads(response)
                if 'image_data' not in data:
                    continue
                
                # ============================================================
                # 2. DESCODIFICAÇÃO (receção + descodificação)
                # ============================================================
                t_decode_start = time.perf_counter()
                img_bytes = bytes.fromhex(data['image_data'])  # Converte hexadecimal para bytes
                np_arr = np.frombuffer(img_bytes, np.uint8)    # Cria array NumPy
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) # Descodifica JPEG
                t_decode_end = time.perf_counter()
                decode_time_ms = (t_decode_end - t_decode_start) * 1000
                self.timings['decode'].append(decode_time_ms)
                
                # Atualiza FPS para a etapa de receção/descodificação
                fps_monitor.update('receive_decode')
                
                if frame is None:
                    continue
                
                # ============================================================
                # 3. INFERÊNCIA YOLO
                # ============================================================
                t_yolo_start = time.perf_counter()
                results = self.detector.detect(frame)  # Executa a inferência
                t_yolo_end = time.perf_counter()
                yolo_total_ms = (t_yolo_end - t_yolo_start) * 1000
                self.timings['yolo_total'].append(yolo_total_ms)
                
                # Atualiza FPS para a etapa de inferência
                fps_monitor.update('yolo_inference')
                
                # ============================================================
                # EXTRAÇÃO DOS TEMPOS INTERNOS DO YOLO
                # ============================================================
                if hasattr(results, 'speed'):
                    yolo_preprocess = results.speed.get('preprocess', 0)
                    yolo_inference = results.speed.get('inference', 0)
                    yolo_postprocess = results.speed.get('postprocess', 0)
                else:
                    # Estimativa se os tempos internos não estiverem disponíveis
                    yolo_preprocess = yolo_total_ms * 0.05
                    yolo_inference = yolo_total_ms * 0.92
                    yolo_postprocess = yolo_total_ms * 0.03
                
                self.timings['yolo_preprocess'].append(yolo_preprocess)
                self.timings['yolo_inference'].append(yolo_inference)
                self.timings['yolo_postprocess'].append(yolo_postprocess)
                
                # Atualiza métricas do modelo
                metrics = model_metrics.update(results)
                
                # ============================================================
                # 4. DESENHO DAS DETEÇÕES
                # ============================================================
                t_draw_start = time.perf_counter()
                annotated_frame = self.detector.draw(results)  # Desenha bounding boxes
                t_draw_end = time.perf_counter()
                draw_time_ms = (t_draw_end - t_draw_start) * 1000
                self.timings['draw'].append(draw_time_ms)
                
                num_detections = len(results.boxes) if results.boxes is not None else 0
                
                # ============================================================
                # 5. EXIBIÇÃO
                # ============================================================
                t_display_start = time.perf_counter()
                
                # Adiciona informações de métricas ao frame
                y_pos = 30
                cv2.putText(annotated_frame, f"FPS: {fps_monitor.total_fps:.1f}", (10, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Objects: {num_detections}", (10, y_pos + 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(annotated_frame, f"Network: {network_total_ms:.1f}ms", (10, y_pos + 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
                cv2.putText(annotated_frame, f"Decode: {decode_time_ms:.1f}ms", (10, y_pos + 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(annotated_frame, f"YOLO: {yolo_total_ms:.1f}ms", (10, y_pos + 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(annotated_frame, f"Draw: {draw_time_ms:.1f}ms", (10, y_pos + 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                cv2.imshow('YOLO Classification', annotated_frame)  # Mostra o frame
                
                t_display_end = time.perf_counter()
                display_time_ms = (t_display_end - t_display_start) * 1000
                self.timings['display'].append(display_time_ms)
                
                # Atualiza FPS para a etapa de exibição
                fps_monitor.update('display')
                
                # ============================================================
                # 6. CÁLCULO DO TEMPO TOTAL
                # ============================================================
                total_client_ms = network_total_ms + decode_time_ms + yolo_total_ms + draw_time_ms + display_time_ms
                self.timings['total_client'].append(total_client_ms)
                
                self.total_frames += 1
                
                # ============================================================
                # IMPRESSÃO DO RESUMO (A CADA 5 SEGUNDOS)
                # ============================================================
                current_time = time.time()
                if current_time - last_print_time >= 5.0:
                    self._print_metrics_summary()
                    last_print_time = current_time
                
                # ============================================================
                # VERIFICAÇÃO DA TECLA DE SAÍDA
                # ============================================================
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' ou ESC
                    print("\nUsuário interrompeu")
                    break
                
                # ============================================================
                # CONTROLO DE FPS
                # ============================================================
                elapsed = time.time() - t_request_start
                sleep_time = max(0, (1.0/self.target_fps) - elapsed)  # Calcula o tempo de espera
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
                
            except Exception as e:
                print(f"Erro: {e}")
                await asyncio.sleep(0.1)
        
        # ============================================================
        # LIMPEZA FINAL
        # ============================================================
        cv2.destroyAllWindows()
        self._print_final_stats()
        
        if system_monitor:
            system_monitor.stop()  # Para a monitorização do sistema
    
    def _print_metrics_summary(self):
        """Imprime um resumo das métricas (CPU, FPS, modelo)."""
        global system_monitor, fps_monitor, model_metrics
        
        print("\n" + "="*70)
        print(f"METRICS SUMMARY (Frame {self.total_frames})")
        print("="*70)
        
        # Métricas do sistema (CPU/RAM)
        if system_monitor:
            stats = system_monitor.get_stats()
            print(f"CPU: {stats['cpu']['avg']:.1f}% (avg) | {stats['cpu']['max']:.1f}% (peak)")
            print(f"RAM: {stats['ram']['avg']:.0f}MB (avg) | {stats['ram']['max']:.0f}MB (peak)")
        
        # Métricas de FPS por etapa
        if fps_monitor:
            fps_stats = fps_monitor.get_stats()
            print(f"\nFPS:")
            for stage, values in fps_stats.items():
                if stage != 'total':
                    print(f"   {stage}: {values['avg']:.1f} (avg) | {values['min']:.1f} (min) | {values['max']:.1f} (max)")
            print(f"   Total: {fps_stats['total']['current']:.1f}")
        
        # Métricas do modelo YOLO
        if model_metrics:
            stats = model_metrics.get_stats()
            print(f"\nModel:")
            print(f"   Avg Confidence: {stats['avg_confidence']['avg']:.3f}")
            print(f"   Avg Detections: {stats['num_detections']['avg']:.1f}")
            print(f"   Detection Rate: {stats['detection_rate']:.1f}%")
        
        print("="*70)
    
    def _print_final_stats(self):
        """Imprime as estatísticas finais do cliente."""
        global system_monitor, fps_monitor, model_metrics
        
        print("\n" + "="*70)
        print("FINAL STATISTICS")
        print("="*70)
        print(f"Total frames processed: {self.total_frames}")
        
        # Recursos do sistema
        if system_monitor:
            stats = system_monitor.get_stats()
            print("\n--- SYSTEM RESOURCES ---")
            print(f"CPU Average: {stats['cpu']['avg']:.1f}%")
            print(f"CPU Peak:    {stats['cpu']['max']:.1f}%")
            print(f"RAM Average: {stats['ram']['avg']:.0f} MB")
            print(f"RAM Peak:    {stats['ram']['max']:.0f} MB")
            print(f"RAM Total:   {stats['ram']['total_mb']:.0f} MB")
        
        # Métricas de FPS
        if fps_monitor:
            fps_stats = fps_monitor.get_stats()
            print("\n--- FPS METRICS ---")
            for stage, values in fps_stats.items():
                if stage != 'total':
                    print(f"{stage:20s}: Avg: {values['avg']:6.1f} | Min: {values['min']:6.1f} | Max: {values['max']:6.1f}")
            print(f"Total FPS: {fps_stats['total']['current']:.1f}")
        
        # Métricas do modelo
        if model_metrics:
            stats = model_metrics.get_stats()
            print("\n--- MODEL METRICS ---")
            print(f"Avg Confidence:  {stats['avg_confidence']['avg']:.3f}")
            print(f"Avg Detections:  {stats['num_detections']['avg']:.1f}")
            print(f"Detection Rate:  {stats['detection_rate']:.1f}%")
            print(f"Total Samples:   {stats['num_detections']['samples']}")
        
        # Métricas de temporização
        print("\n--- TIMING METRICS (avg) ---")
        if self.timings['request_send']:
            print(f"Request Send:   {sum(self.timings['request_send'])/len(self.timings['request_send']):6.1f}ms")
        if self.timings['response_wait']:
            print(f"Response Wait:  {sum(self.timings['response_wait'])/len(self.timings['response_wait']):6.1f}ms")
        if self.timings['network_total']:
            print(f"Network Total:  {sum(self.timings['network_total'])/len(self.timings['network_total']):6.1f}ms")
        if self.timings['decode']:
            print(f"Decode:         {sum(self.timings['decode'])/len(self.timings['decode']):6.1f}ms")
        if self.timings['yolo_total']:
            print(f"YOLO Total:     {sum(self.timings['yolo_total'])/len(self.timings['yolo_total']):6.1f}ms")
        if self.timings['draw']:
            print(f"Draw:           {sum(self.timings['draw'])/len(self.timings['draw']):6.1f}ms")
        if self.timings['display']:
            print(f"Display:        {sum(self.timings['display'])/len(self.timings['display']):6.1f}ms")
        if self.timings['total_client']:
            print(f"TOTAL:          {sum(self.timings['total_client'])/len(self.timings['total_client']):6.1f}ms")
        
        print("="*70)
    
    def print_stats(self):
        """Método legado para compatibilidade."""
        self._print_final_stats()
    
    def stop(self):
        """Para o cliente."""
        self.running = False


class OptimizedWebClient:
    """
    Cliente de UI Web (otimizado para exibição no browser).
    Este modo oferece acessibilidade remota, mas com maior latência.
    """
    
    def __init__(self, ws_url: str, model_path: str, confidence: float, device: str, target_fps: int = 30):
        """
        Inicializa o cliente web.

        Args:
            ws_url: URL do servidor WebSocket
            model_path: Caminho para o modelo YOLO
            confidence: Limiar de confiança
            device: Dispositivo para inferência
            target_fps: FPS alvo
        """
        self.ws_url = ws_url
        self.detector = YoloDetector(model_path, confidence, device)
        self.target_fps = target_fps
        self.frame_interval = 1.0 / target_fps
        self.running = False
        
        # Métricas para exibição web
        self.total_frames = 0
        self.fps = 0
        self.avg_inference_time = 0
        self.current_detections = 0
        self.detections = []
        
        # Armazenamento de tempos
        self.timings = {
            'request_send': deque(maxlen=100),
            'response_wait': deque(maxlen=100),
            'network_total': deque(maxlen=100),
            'decode': deque(maxlen=100),
            'yolo': deque(maxlen=100),
            'draw': deque(maxlen=100)
        }
        
        # Métricas internas
        self.inference_times = deque(maxlen=30)
        self.last_fps_update = time.time()
        self.fps_frame_count = 0
        self.latest_jpeg = None
        
        # Thread pool para processamento paralelo
        self.executor = ThreadPoolExecutor(max_workers=2)
        
        # Contexto SSL
        self.ssl_context = None
        if ws_url.startswith('wss://'):
            import ssl
            self.ssl_context = ssl._create_unverified_context()
        
        # Estatísticas
        self.stats = {
            'total_frames_received': 0,
            'total_frames_processed': 0,
            'dropped_frames': 0
        }
    
    async def fetch_frames(self, websocket):
        """
        Tarefa em background para buscar frames continuamente.
        
        Args:
            websocket: Objeto WebSocket conectado
        """
        while self.running and not shutdown_event.is_set():
            try:
                frame_start = time.time()
                
                # Medição do tempo de rede
                t_request_start = time.perf_counter()
                await websocket.send(json.dumps({'type': 'request_frame'}))
                t_request_end = time.perf_counter()
                request_send_ms = (t_request_end - t_request_start) * 1000
                self.timings['request_send'].append(request_send_ms)
                
                t_wait_start = time.perf_counter()
                response = await websocket.recv()
                t_wait_end = time.perf_counter()
                response_wait_ms = (t_wait_end - t_wait_start) * 1000
                self.timings['response_wait'].append(response_wait_ms)
                
                network_total_ms = request_send_ms + response_wait_ms
                self.timings['network_total'].append(network_total_ms)
                
                data = json.loads(response)
                
                if 'image_data' not in data:
                    continue
                
                # Descodificação
                t_decode_start = time.perf_counter()
                img_bytes = bytes.fromhex(data['image_data'])
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                t_decode_end = time.perf_counter()
                decode_time_ms = (t_decode_end - t_decode_start) * 1000
                self.timings['decode'].append(decode_time_ms)
                
                if frame is None:
                    continue
                
                self.stats['total_frames_received'] += 1
                
                # Adiciona à fila para processamento
                with queue_lock:
                    if len(frame_queue) >= frame_queue.maxlen:
                        self.stats['dropped_frames'] += 1
                    frame_queue.append(frame)
                
                # Controlo de FPS
                elapsed = time.time() - frame_start
                sleep_time = max(0, self.frame_interval - elapsed)
                await asyncio.sleep(sleep_time)
                
            except Exception as e:
                print(f"Fetch error: {e}")
                await asyncio.sleep(0.1)
    
    def process_frame(self, frame):
        """
        Processa um único frame (inferência + desenho).
        
        Args:
            frame: Imagem a processar
            
        Returns:
            dict: Resultado com JPEG codificado e métricas
        """
        global model_metrics
        
        try:
            # Medição do tempo YOLO
            t_yolo_start = time.perf_counter()
            results = self.detector.detect(frame)
            t_yolo_end = time.perf_counter()
            inference_time = (t_yolo_end - t_yolo_start) * 1000
            self.timings['yolo'].append(inference_time)
            
            # Atualiza métricas do modelo
            if model_metrics:
                model_metrics.update(results)
            
            # Desenho das deteções
            t_draw_start = time.perf_counter()
            annotated_frame = self.detector.draw(results)
            t_draw_end = time.perf_counter()
            draw_time = (t_draw_end - t_draw_start) * 1000
            self.timings['draw'].append(draw_time)
            
            # Obtém informações das deteções
            if hasattr(self.detector, 'get_detection_info'):
                detections = self.detector.get_detection_info(results)
            else:
                detections = []
            
            # Codifica para JPEG com qualidade reduzida (para web)
            _, buffer = cv2.imencode('.jpg', annotated_frame, 
                                    [cv2.IMWRITE_JPEG_QUALITY, 40])
            jpeg_data = buffer.tobytes()
            
            return {
                'jpeg': jpeg_data,
                'inference_time': inference_time,
                'draw_time': draw_time,
                'detections': detections,
                'num_detections': len(detections)
            }
        except Exception as e:
            print(f"Erro de processamento: {e}")
            return None
    
    async def process_frames(self):
        """
        Tarefa em background para processar frames da fila.
        """
        global fps_monitor
        
        while self.running and not shutdown_event.is_set():
            frame = None
            
            # Obtém um frame da fila (se disponível)
            with queue_lock:
                if len(frame_queue) > 0:
                    frame = frame_queue.popleft()
            
            if frame is None:
                await asyncio.sleep(0.005)
                continue
            
            # Processa o frame numa thread separada (para não bloquear)
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(self.executor, self.process_frame, frame)
            
            if result:
                self.total_frames += 1
                self.fps_frame_count += 1
                self.stats['total_frames_processed'] += 1
                
                self.inference_times.append(result['inference_time'])
                self.avg_inference_time = sum(self.inference_times) / len(self.inference_times)
                
                self.detections = result['detections']
                self.current_detections = result['num_detections']
                self.latest_jpeg = result['jpeg']
                
                # Atualiza FPS
                if fps_monitor:
                    fps_monitor.update('display')
                    fps_monitor.update('yolo_inference')
                
                # Atualiza FPS da interface
                current_time = time.time()
                if current_time - self.last_fps_update >= 1.0:
                    self.fps = self.fps_frame_count
                    self.fps_frame_count = 0
                    self.last_fps_update = current_time
                    
                    # Imprime resumo de temporização
                    avg_request = sum(self.timings['request_send']) / len(self.timings['request_send']) if self.timings['request_send'] else 0
                    avg_response = sum(self.timings['response_wait']) / len(self.timings['response_wait']) if self.timings['response_wait'] else 0
                    avg_network = sum(self.timings['network_total']) / len(self.timings['network_total']) if self.timings['network_total'] else 0
                    avg_decode = sum(self.timings['decode']) / len(self.timings['decode']) if self.timings['decode'] else 0
                    avg_yolo = sum(self.timings['yolo']) / len(self.timings['yolo']) if self.timings['yolo'] else 0
                    avg_draw = sum(self.timings['draw']) / len(self.timings['draw']) if self.timings['draw'] else 0
                    
                    print(f"\nWEB CLIENT | FPS: {self.fps}")
                    print(f"   Request: {avg_request:.1f}ms | Response: {avg_response:.1f}ms | Network: {avg_network:.1f}ms")
                    print(f"   Decode: {avg_decode:.1f}ms | YOLO: {avg_yolo:.1f}ms | Draw: {avg_draw:.1f}ms")
                
                # Atualiza dados do servidor web
                self.update_web_server_data()
            
            await asyncio.sleep(0.001)
    
    def update_web_server_data(self):
        """Atualiza os dados partilhados para o servidor web."""
        global web_server
        if web_server:
            web_server.total_frames = self.total_frames
            web_server.fps = self.fps
            web_server.avg_inference_time = round(self.avg_inference_time, 1)
            web_server.current_detections = self.current_detections
            
            web_server.detections = [
                {
                    'class_name': d.get('class_name', 'Unknown'),
                    'confidence': f"{d.get('confidence', 0)*100:.1f}"
                }
                for d in self.detections[:10]
            ]
            
            with WebDisplayHandler.frame_lock:
                WebDisplayHandler.latest_frame = self.latest_jpeg
    
    async def run(self):
        """Executa o cliente web."""
        global system_monitor, fps_monitor, model_metrics
        
        import websockets
        
        # Inicializa métricas
        system_monitor = SystemMonitor(interval=1.0, max_samples=120)
        system_monitor.start()
        
        fps_monitor = FPSMonitor(window_size=30)
        model_metrics = ModelMetrics()
        
        print(f"\n🔌 A conectar a {self.ws_url}...")
        
        # Tenta conectar (com SSL primeiro, depois sem)
        try:
            async with websockets.connect(self.ws_url, ssl=self.ssl_context) as websocket:
                await self._process_stream(websocket)
        except Exception as e:
            print(f"Falha com wss://, tentar utilizar ws://...")
            ws_url_http = self.ws_url.replace('wss://', 'ws://')
            try:
                async with websockets.connect(ws_url_http) as websocket:
                    self.ws_url = ws_url_http
                    await self._process_stream(websocket)
            except Exception as e2:
                print(f"❌ Erro de conexão: {e2}")
        
        if system_monitor:
            system_monitor.stop()
    
    async def _process_stream(self, websocket):
        """
        Processa o stream após a conexão.
        
        Args:
            websocket: Objeto WebSocket conectado
        """
        print("Conectado ao servidor streaming")
        
        try:
            welcome = await websocket.recv()
            print(f"{welcome}")
        except:
            pass
        
        self.running = True
        
        # Inicia as tarefas em background
        fetch_task = asyncio.create_task(self.fetch_frames(websocket))
        process_task = asyncio.create_task(self.process_frames())
        
        last_print_time = time.time()
        
        # Loop principal
        while self.running and not shutdown_event.is_set():
            # Imprime resumo a cada 10 segundos
            current_time = time.time()
            if current_time - last_print_time >= 10.0:
                self._print_metrics_summary()
                last_print_time = current_time
            
            await asyncio.sleep(0.1)
        
        # Cancela as tarefas
        fetch_task.cancel()
        process_task.cancel()
        
        self._print_final_stats()
    
    def _print_metrics_summary(self):
        """Imprime resumo de métricas para o cliente web."""
        global system_monitor, fps_monitor, model_metrics
        
        print("\n" + "="*70)
        print(f"WEB CLIENT METRICS (Frame {self.total_frames})")
        print("="*70)
        
        if system_monitor:
            stats = system_monitor.get_stats()
            print(f"CPU: {stats['cpu']['avg']:.1f}% (avg) | {stats['cpu']['max']:.1f}% (peak)")
            print(f"RAM: {stats['ram']['avg']:.0f}MB (avg) | {stats['ram']['max']:.0f}MB (peak)")
        
        if fps_monitor:
            fps_stats = fps_monitor.get_stats()
            print(f"\nFPS: {fps_stats['total']['current']:.1f}")
            for stage, values in fps_stats.items():
                if stage != 'total':
                    print(f"   {stage}: {values['avg']:.1f} (avg)")
        
        if model_metrics:
            stats = model_metrics.get_stats()
            print(f"\nModel:")
            print(f"   Avg Confidence: {stats['avg_confidence']['avg']:.3f}")
            print(f"   Detection Rate: {stats['detection_rate']:.1f}%")
        
        print("="*70)
    
    def _print_final_stats(self):
        """Imprime estatísticas finais do cliente web."""
        global system_monitor, fps_monitor, model_metrics
        
        print("\n" + "="*70)
        print("WEB CLIENT FINAL STATISTICS")
        print("="*70)
        print(f"Frames received: {self.stats['total_frames_received']}")
        print(f"Frames processed: {self.stats['total_frames_processed']}")
        print(f"Frames dropped: {self.stats['dropped_frames']}")
        
        if system_monitor:
            stats = system_monitor.get_stats()
            print(f"\nCPU Average: {stats['cpu']['avg']:.1f}%")
            print(f"CPU Peak:    {stats['cpu']['max']:.1f}%")
            print(f"RAM Average: {stats['ram']['avg']:.0f} MB")
            print(f"RAM Peak:    {stats['ram']['max']:.0f} MB")
        
        if fps_monitor:
            fps_stats = fps_monitor.get_stats()
            print(f"\nFPS: {fps_stats['total']['current']:.1f}")
        
        if model_metrics:
            stats = model_metrics.get_stats()
            print(f"\nAvg Confidence: {stats['avg_confidence']['avg']:.3f}")
            print(f"Detection Rate: {stats['detection_rate']:.1f}%")
        
        print("="*70)
    
    def stop(self):
        """Para o cliente."""
        self.running = False
        self.executor.shutdown(wait=False)


def run_web_server_thread(port, use_https, cert_path):
    """
    Executa o servidor web numa thread separada.
    
    Args:
        port: Porta para o servidor
        use_https: Se True, usa HTTPS com certificados
        cert_path: Caminho para os certificados
    """
    global web_server
    
    # Classe personalizada para o servidor web
    class CustomWebServer(HTTPServer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.total_frames = 0
            self.fps = 0
            self.avg_inference_time = 0
            self.current_detections = 0
            self.detections = []
    
    # Configuração HTTPS (se solicitado)
    if use_https:
        import ssl
        from app.web.server import generate_self_signed_cert
        
        web_server = CustomWebServer(('0.0.0.0', port), WebDisplayHandler)
        cert_full_path, key_full_path = generate_self_signed_cert(cert_path)
        
        if cert_full_path and key_full_path:
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_context.load_cert_chain(cert_full_path, key_full_path)
            web_server.socket = ssl_context.wrap_socket(web_server.socket, server_side=True)
            protocol = "https"
        else:
            protocol = "http"
    else:
        web_server = CustomWebServer(('0.0.0.0', port), WebDisplayHandler)
        protocol = "http"
    
    # Obtém o IP local para exibição
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except:
        local_ip = "localhost"
    
    print(f"\nInterface web disponível:")
    print(f"   {protocol}://localhost:{port}")
    print(f"   {protocol}://{local_ip}:{port}")
    print("   Pressione Ctrl+C para parar\n")
    
    web_server.serve_forever()  # Mantém o servidor em execução


def signal_handler(signum, frame):
    """
    Handler para sinais (Ctrl+C) para encerramento gracioso.
    
    Args:
        signum: Número do sinal
        frame: Frame atual
    """
    print("\n\nA encerrar...")
    shutdown_event.set()
    if ws_client:
        ws_client.stop()
    if web_server:
        web_server.shutdown()
    sys.exit(0)


def main():
    """
    Função principal do cliente de classificação.
    Apresenta o menu, configura a conexão e inicia o cliente.
    """
    # Mostra o menu de seleção de modo
    display_mode = show_menu()
    
    # Obtém a configuração do servidor (tenta múltiplos IPs)
    ws_url, target_fps = get_server_config()
    
    # Configurações fixas
    model_path = DEFAULT_MODEL
    confidence = DEFAULT_CONFIDENCE
    device = 'cpu'  # Sempre CPU (pode ser alterado para 'cuda' se disponível)
    
    # ============================================================
    # INFORMAÇÕES DE INICIALIZAÇÃO
    # ============================================================
    print("\n" + "="*50)
    print("INICIANDO CLASSIFICAÇÃO")
    print("="*50)
    print(f"Modo de display: {'OpenCV' if display_mode == 'opencv' else 'Web UI'}")
    print(f"Servidor: {ws_url}")
    print(f"Modelo: {model_path}")
    print(f"Dispositivo: CPU")
    print(f"Confidence: {confidence}")
    print(f"FPS alvo: {target_fps}")
    print("="*50)
    print("\nA iniciar...\n")
    
    # ============================================================
    # CONFIGURAÇÃO DOS HANDLERS DE SINAL
    # ============================================================
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    global ws_client
    
    # ============================================================
    # MODO OPENCV (PREFERENCIAL - BAIXA LATÊNCIA)
    # ============================================================
    if display_mode == 'opencv':
        ws_client = OpenCVClient(ws_url, model_path, confidence, device, target_fps)
        try:
            asyncio.run(ws_client.run())
        except KeyboardInterrupt:
            print("\nPrograma terminado")
    
    # ============================================================
    # MODO WEB (ALTERNATIVO - ACESSIBILIDADE)
    # ============================================================
    else:  # web mode
        ws_client = OptimizedWebClient(ws_url, model_path, confidence, device, target_fps)
        
        # Determina se usa HTTPS baseado na URL do WebSocket
        use_https = ws_url.startswith('wss')
        web_port = 8443 if use_https else 8080
        
        # Inicia o servidor web numa thread separada
        web_thread = threading.Thread(
            target=run_web_server_thread,
            args=(web_port, use_https, 'certs'),
            daemon=True
        )
        web_thread.start()
        
        time.sleep(1)  # Aguarda o servidor iniciar
        
        try:
            asyncio.run(ws_client.run())
        except KeyboardInterrupt:
            print("\n👋 Programa terminado")
        finally:
            if web_server:
                web_server.shutdown()


# ============================================================
# PONTO DE ENTRADA
# ============================================================
if __name__ == "__main__":
    main()