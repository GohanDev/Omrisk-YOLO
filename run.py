"""
YOLO Classification Client - Dual Mode (OpenCV or Web UI)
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

# Global variables
web_server = None
ws_client = None
shutdown_event = threading.Event()
frame_queue = deque(maxlen=2)
queue_lock = threading.Lock()

# Configurações padrão
DEFAULT_IP = '192.168.1.80'
DEFAULT_PORT = '3001'
DEFAULT_MODEL = 'models/yolov8n.pt'
DEFAULT_CONFIDENCE = 0.5
DEFAULT_TARGET_FPS = 30

def show_menu():
    """Display interactive menu"""
    print("\n" + "="*50)
    print("🎯 CLIENTE DE CLASSIFICAÇÃO YOLO")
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
    """Get WebSocket server configuration (simplified)"""
    ws_url = f"wss://{DEFAULT_IP}:{DEFAULT_PORT}"
    print(f"\n✅ A usar servidor: {ws_url}")
    return ws_url, DEFAULT_TARGET_FPS

class OpenCVClient:
    """Simple OpenCV display client (original behavior)"""
    
    def __init__(self, ws_url: str, model_path: str, confidence: float, device: str, target_fps: int = 30):
        self.ws_url = ws_url
        self.detector = YoloDetector(model_path, confidence, device)
        self.target_fps = target_fps
        self.running = False
        self.total_frames = 0
        self.fps = 0
        self.last_fps_update = time.time()
        self.fps_frame_count = 0
        
        # SSL context - tenta wss primeiro, se falhar usa ws
        self.ssl_context = None
        if ws_url.startswith('wss://'):
            import ssl
            self.ssl_context = ssl._create_unverified_context()
    
    async def run(self):
        """Run OpenCV display client"""
        import websockets
        
        print(f"\n A conectar a {self.ws_url}...")
        
        # Tentativa com SSL primeiro
        try:
            async with websockets.connect(self.ws_url, ssl=self.ssl_context) as websocket:
                await self._process_stream(websocket)
        except Exception as e:
            print(f"Falha com wss://, a tentar ws://...")
            # Tentar sem SSL
            ws_url_http = self.ws_url.replace('wss://', 'ws://')
            try:
                async with websockets.connect(ws_url_http) as websocket:
                    self.ws_url = ws_url_http
                    await self._process_stream(websocket)
            except Exception as e2:
                print(f"Erro de conexão: {e2}")
    
    async def _process_stream(self, websocket):
        """Process the stream after connection"""
        print("A conectar ao servidor websocket...")
        
        # Receive welcome message
        welcome = await websocket.recv()
        print(f"📨 {welcome}")
        
        self.running = True
        
        # Create window
        cv2.namedWindow('YOLO Classification', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('YOLO Classification', 1280, 720)
        
        print("\n🎯 A iniciar a classificação...")
        print("📊 Pressione 'q' ou 'ESC' para sair")
        print("-"*50)
        
        while self.running:
            try:
                # Request frame
                start_time = time.time()
                await websocket.send(json.dumps({'type': 'request_frame'}))
                
                # Receive response
                response = await websocket.recv()
                data = json.loads(response)
                
                if 'image_data' not in data:
                    continue
                
                # Decode frame
                img_bytes = bytes.fromhex(data['image_data'])
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    continue
                
                # Run detection
                inference_start = time.time()
                results = self.detector.detect(frame)
                inference_time = (time.time() - inference_start) * 1000
                
                # Draw detections
                annotated_frame = self.detector.draw(results)
                
                # Add FPS and inference time text
                cv2.putText(annotated_frame, f"FPS: {self.fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Inference: {inference_time:.1f}ms", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Show frame
                cv2.imshow('YOLO Classification', annotated_frame)
                
                # Update metrics
                self.total_frames += 1
                self.fps_frame_count += 1
                
                # Update FPS
                current_time = time.time()
                if current_time - self.last_fps_update >= 1.0:
                    self.fps = self.fps_frame_count
                    self.fps_frame_count = 0
                    self.last_fps_update = current_time
                    
                    # Print status
                    print(f"📊 Frame {self.total_frames}: FPS={self.fps:.1f} | "
                          f"Inferência={inference_time:.1f}ms | "
                          f"Objetos={len(results.boxes) if results.boxes else 0}")
                
                # Check for exit key
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # q or ESC
                    print("\n🛑 Usuário interrompeu")
                    break
                
                # Control FPS
                elapsed = time.time() - start_time
                sleep_time = max(0, (1.0/self.target_fps) - elapsed)
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
                
            except Exception as e:
                print(f"Erro: {e}")
                await asyncio.sleep(0.1)
        
        cv2.destroyAllWindows()
        self.print_stats()
    
    def print_stats(self):
        """Print final statistics"""
        print("\n" + "="*50)
        print("ESTATÍSTICAS FINAIS")
        print("="*50)
        print(f"Total de frames processados: {self.total_frames}")
        print(f"Média de FPS: {self.fps:.1f}")
        print("="*50)
    
    def stop(self):
        """Stop the client"""
        self.running = False

class OptimizedWebClient:
    """Web UI client (optimized for browser display)"""
    
    def __init__(self, ws_url: str, model_path: str, confidence: float, device: str, target_fps: int = 30):
        self.ws_url = ws_url
        self.detector = YoloDetector(model_path, confidence, device)
        self.target_fps = target_fps
        self.frame_interval = 1.0 / target_fps
        self.running = False
        
        # Metrics for web display
        self.total_frames = 0
        self.fps = 0
        self.avg_inference_time = 0
        self.current_detections = 0
        self.detections = []
        
        # Internal metrics
        self.inference_times = deque(maxlen=30)
        self.last_fps_update = time.time()
        self.fps_frame_count = 0
        self.latest_jpeg = None
        
        # Thread pool for parallel processing
        self.executor = ThreadPoolExecutor(max_workers=2)
        
        # SSL context - tenta wss primeiro
        self.ssl_context = None
        if ws_url.startswith('wss://'):
            import ssl
            self.ssl_context = ssl._create_unverified_context()
        
        # Statistics
        self.stats = {
            'total_frames_received': 0,
            'total_frames_processed': 0,
            'dropped_frames': 0
        }
    
    async def fetch_frames(self, websocket):
        """Background task to fetch frames continuously"""
        while self.running and not shutdown_event.is_set():
            try:
                frame_start = time.time()
                
                await websocket.send(json.dumps({'type': 'request_frame'}))
                response = await websocket.recv()
                data = json.loads(response)
                
                if 'image_data' not in data:
                    continue
                
                img_bytes = bytes.fromhex(data['image_data'])
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    continue
                
                self.stats['total_frames_received'] += 1
                
                with queue_lock:
                    if len(frame_queue) >= frame_queue.maxlen:
                        self.stats['dropped_frames'] += 1
                    frame_queue.append(frame)
                
                elapsed = time.time() - frame_start
                sleep_time = max(0, self.frame_interval - elapsed)
                await asyncio.sleep(sleep_time)
                
            except Exception as e:
                print(f"Fetch error: {e}")
                await asyncio.sleep(0.1)
    
    def process_frame(self, frame):
        """Process a single frame"""
        try:
            process_start = time.time()
            
            results = self.detector.detect(frame)
            inference_time = (time.time() - process_start) * 1000
            
            annotated_frame = self.detector.draw(results)
            
            if hasattr(self.detector, 'get_detection_info'):
                detections = self.detector.get_detection_info(results)
            else:
                detections = []
            
            # Compress with lower quality for web
            _, buffer = cv2.imencode('.jpg', annotated_frame, 
                                    [cv2.IMWRITE_JPEG_QUALITY, 40])
            jpeg_data = buffer.tobytes()
            
            return {
                'jpeg': jpeg_data,
                'inference_time': inference_time,
                'detections': detections,
                'num_detections': len(detections)
            }
        except Exception as e:
            print(f"Erro de processamento: {e}")
            return None
    
    async def process_frames(self):
        """Background task to process frames"""
        while self.running and not shutdown_event.is_set():
            frame = None
            
            with queue_lock:
                if len(frame_queue) > 0:
                    frame = frame_queue.popleft()
            
            if frame is None:
                await asyncio.sleep(0.005)
                continue
            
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
                
                current_time = time.time()
                if current_time - self.last_fps_update >= 1.0:
                    self.fps = self.fps_frame_count
                    self.fps_frame_count = 0
                    self.last_fps_update = current_time
                    
                    print(f"📊 FPS: {self.fps} | Inferência: {self.avg_inference_time:.1f}ms | "
                          f"Deteções: {self.current_detections}")
                
                self.update_web_server_data()
            
            await asyncio.sleep(0.001)
    
    def update_web_server_data(self):
        """Update shared data for web server"""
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
        """Run web client"""
        import websockets
        
        print(f"\n🔌 A conectar a {self.ws_url}...")
        
        # Tentativa com SSL primeiro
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
    
    async def _process_stream(self, websocket):
        """Process the stream after connection"""
        print("✅ Conectado ao servidor streaming")
        
        welcome = await websocket.recv()
        print(f"📨 {welcome}")
        
        self.running = True
        
        fetch_task = asyncio.create_task(self.fetch_frames(websocket))
        process_task = asyncio.create_task(self.process_frames())
        
        while self.running and not shutdown_event.is_set():
            await asyncio.sleep(0.1)
        
        fetch_task.cancel()
        process_task.cancel()
    
    def stop(self):
        """Stop the client"""
        self.running = False
        self.executor.shutdown(wait=False)

def run_web_server_thread(port, use_https, cert_path):
    """Run web server in a separate thread"""
    global web_server
    
    class CustomWebServer(HTTPServer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.total_frames = 0
            self.fps = 0
            self.avg_inference_time = 0
            self.current_detections = 0
            self.detections = []
    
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
    
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except:
        local_ip = "localhost"
    
    print(f"\n Interface web disponível:")
    print(f"   {protocol}://localhost:{port}")
    print(f"   {protocol}://{local_ip}:{port}")
    print("   Pressione Ctrl+C para parar\n")
    
    web_server.serve_forever()

def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully"""
    print("\n\n A encerrar...")
    shutdown_event.set()
    if ws_client:
        ws_client.stop()
    if web_server:
        web_server.shutdown()
    sys.exit(0)

def main():
    # Show menu
    display_mode = show_menu()
    
    # Get configuration (simplified - no questions)
    ws_url, target_fps = get_server_config()
    
    # Configurações fixas
    model_path = DEFAULT_MODEL
    confidence = DEFAULT_CONFIDENCE
    device = 'cpu'  # Sempre CPU
    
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
    print("\n🎯 A iniciar...\n")
    
    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    global ws_client
    
    if display_mode == 'opencv':
        # OpenCV mode (original behavior)
        ws_client = OpenCVClient(ws_url, model_path, confidence, device, target_fps)
        try:
            asyncio.run(ws_client.run())
        except KeyboardInterrupt:
            print("\n👋 Programa terminado")
    
    else:  # web mode
        # Web UI mode
        ws_client = OptimizedWebClient(ws_url, model_path, confidence, device, target_fps)
        
        # Start web server (port 8080 for HTTP, 8443 for HTTPS)
        use_https = ws_url.startswith('wss')
        web_port = 8443 if use_https else 8080
        
        web_thread = threading.Thread(
            target=run_web_server_thread,
            args=(web_port, use_https, 'certs'),
            daemon=True
        )
        web_thread.start()
        
        time.sleep(1)
        
        try:
            asyncio.run(ws_client.run())
        except KeyboardInterrupt:
            print("\n👋 Programa terminado")
        finally:
            if web_server:
                web_server.shutdown()

if __name__ == "__main__":
    main()