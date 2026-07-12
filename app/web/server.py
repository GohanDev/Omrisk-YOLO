# app/web/server.py

import cv2
import threading
import json
import os
import ssl
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse


class WebDisplayHandler(BaseHTTPRequestHandler):
    """
    Handler HTTP para servir a interface web de visualização.
    Serve a página HTML, ficheiros estáticos (CSS/JS), frames anotados e estado do sistema.
    """
    
    # ============================================================
    # VARIÁVEIS DE CLASSE (PARTILHADAS ENTRE INSTÂNCIAS)
    # ============================================================
    latest_frame = None          # Último frame anotado (JPEG)
    frame_lock = threading.Lock() # Lock para acesso thread-safe ao frame
    
    def log_message(self, format, *args):
        """
        Suprime os logs padrão do servidor HTTP.
        """
        pass
    
    def do_GET(self):
        """
        Processa pedidos GET HTTP.
        Mapeia diferentes caminhos para diferentes respostas.
        """
        parsed_path = urlparse(self.path)
        path = parsed_path.path
        
        # ============================================================
        # ROTAS
        # ============================================================
        if path == '/' or path == '/index.html':
            self.serve_html()          # Página principal
        elif path == '/frame.jpg':
            self.serve_frame()         # Último frame classificado
        elif path == '/status':
            self.serve_status()        # Estado do sistema (JSON)
        elif path.startswith('/static/'):
            self.serve_static(path)    # Ficheiros estáticos (CSS, JS)
        else:
            self.send_error(404)       # Rota não encontrada
    
    def serve_html(self):
        """
        Serve a página HTML principal a partir da pasta templates.
        """
        try:
            # Constrói o caminho para o ficheiro index.html
            template_path = os.path.join(os.path.dirname(__file__), 'template', 'index.html')
            
            # Lê o conteúdo do ficheiro HTML
            with open(template_path, 'r', encoding='utf-8') as f:
                html = f.read()
            
            # Envia a resposta HTTP
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(html.encode('utf-8'))
        except Exception as e:
            self.send_error(500, f"Error loading template: {e}")
    
    def serve_static(self, path):
        """
        Serve ficheiros estáticos (CSS, JavaScript, imagens).

        Args:
            path: Caminho do pedido (ex: '/static/css/style.css')
        """
        # Remove o prefixo '/static/' para obter o caminho relativo
        relative_path = path[8:]  # len('/static/') = 8
        file_path = os.path.join(os.path.dirname(__file__), 'static', relative_path)
        
        # Verifica se o ficheiro existe
        if not os.path.exists(file_path):
            self.send_error(404)
            return
        
        # ============================================================
        # DETERMINAÇÃO DO TIPO MIME
        # ============================================================
        if file_path.endswith('.css'):
            content_type = 'text/css'
        elif file_path.endswith('.js'):
            content_type = 'application/javascript'
        else:
            content_type = 'application/octet-stream'
        
        try:
            # Lê o conteúdo do ficheiro
            with open(file_path, 'rb') as f:
                content = f.read()
            
            # Envia a resposta HTTP
            self.send_response(200)
            self.send_header('Content-type', content_type)
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self.send_error(500)
    
    def serve_frame(self):
        """
        Serve o último frame anotado (formato JPEG).
        """
        # Define os cabeçalhos para imagem JPEG
        self.send_response(200)
        self.send_header('Content-type', 'image/jpeg')
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        self.end_headers()
        
        # Obtém o último frame com proteção por lock
        with WebDisplayHandler.frame_lock:
            if WebDisplayHandler.latest_frame is not None:
                # Envia o frame existente
                self.wfile.write(WebDisplayHandler.latest_frame)
            else:
                # Cria uma imagem preta (640x480) se não houver frame
                blank_image = np.zeros((480, 640, 3), dtype=np.uint8)
                _, buffer = cv2.imencode('.jpg', blank_image)
                self.wfile.write(buffer.tobytes())
    
    def serve_status(self):
        """
        Serve informações de estado como JSON.
        """
        # Obtém as métricas do servidor
        status = {
            'total_frames': getattr(self.server, 'total_frames', 0),
            'fps': getattr(self.server, 'fps', 0),
            'avg_inference_time': getattr(self.server, 'avg_inference_time', 0),
            'current_detections': getattr(self.server, 'current_detections', 0),
            'detections': getattr(self.server, 'detections', [])
        }
        
        # Envia a resposta JSON
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(status).encode())


def generate_self_signed_cert(cert_path="certs", cert_file="cert.pem", key_file="key.pem"):
    """
    Gera um certificado autoassinado para desenvolvimento.

    Args:
        cert_path: Caminho para a pasta dos certificados
        cert_file: Nome do ficheiro do certificado
        key_file: Nome do ficheiro da chave privada

    Returns:
        tuple: (caminho_certificado, caminho_chave) ou (None, None) se falhar
    """
    import subprocess
    from pathlib import Path
    
    # Cria a pasta de certificados se não existir
    Path(cert_path).mkdir(parents=True, exist_ok=True)
    
    cert_full_path = os.path.join(cert_path, cert_file)
    key_full_path = os.path.join(cert_path, key_file)
    
    # Verifica se os certificados já existem
    if os.path.exists(cert_full_path) and os.path.exists(key_full_path):
        print(f"✅ Certificates already exist: {cert_full_path}")
        return cert_full_path, key_full_path
    
    print(f"🔐 Generating self-signed certificate...")
    
    # ============================================================
    # COMANDO OPENSSL PARA GERAR CERTIFICADO AUTOASSINADO
    # ============================================================
    cmd = [
        'openssl', 'req', '-x509', '-newkey', 'rsa:4096',
        '-keyout', key_full_path,           # Ficheiro da chave privada
        '-out', cert_full_path,             # Ficheiro do certificado
        '-days', '365',                     # Validade de 1 ano
        '-nodes',                           # Sem encriptação da chave
        '-subj', '/C=PT/ST=Lisbon/L=Lisbon/O=Omrisk/CN=localhost'  # Dados do certificado
    ]
    
    try:
        # Executa o comando openssl
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"✅ Certificate generated: {cert_full_path}")
        print(f"✅ Private key generated: {key_full_path}")
        return cert_full_path, key_full_path
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to generate certificate: {e}")
        print("   Make sure openssl is installed: sudo apt-get install openssl")
        return None, None


def start_web_server(port=8443, use_https=True, cert_path="certs", cert_file="cert.pem", key_file="key.pem"):
    """
    Inicia o servidor HTTP ou HTTPS para visualização web.

    Args:
        port: Porta para escuta (8443 para HTTPS, 8080 para HTTP)
        use_https: Se True, usa HTTPS com certificados
        cert_path: Caminho para a pasta dos certificados
        cert_file: Nome do ficheiro do certificado
        key_file: Nome do ficheiro da chave privada
    """
    # Cria o servidor HTTP
    server = HTTPServer(('0.0.0.0', port), WebDisplayHandler)
    
    # ============================================================
    # CONFIGURAÇÃO HTTPS (SE SOLICITADO)
    # ============================================================
    if use_https:
        # Gera ou carrega os certificados
        cert_full_path, key_full_path = generate_self_signed_cert(cert_path, cert_file, key_file)
        
        if cert_full_path and key_full_path:
            # Cria o contexto SSL
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            try:
                # Carrega o certificado e a chave
                ssl_context.load_cert_chain(cert_full_path, key_full_path)
                # Envolve o socket com SSL
                server.socket = ssl_context.wrap_socket(server.socket, server_side=True)
                protocol = "https"
                print(f"\nHTTPS server started with SSL/TLS")
            except Exception as e:
                print(f"Failed to load certificate: {e}")
                print("   Falling back to HTTP...")
                protocol = "http"
                use_https = False
        else:
            print("⚠️ Could not generate certificates, falling back to HTTP...")
            protocol = "http"
            use_https = False
    else:
        protocol = "http"
    
    # ============================================================
    # OBTÉM O IP LOCAL PARA EXIBIÇÃO
    # ============================================================
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except:
        local_ip = "localhost"
    
    # ============================================================
    # EXIBE AS INFORMAÇÕES DE ACESSO
    # ============================================================
    print(f"\n🌐 Web interface available at:")
    print(f"   {protocol}://localhost:{port}")
    print(f"   {protocol}://{local_ip}:{port}")
    print(f"   (Access from other devices at your IP address)\n")
    
    # ============================================================
    # LOOP PRINCIPAL DO SERVIDOR
    # ============================================================
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 Web server stopped")
        server.shutdown()


# ============================================================
# FUNÇÕES DE CONVENIÊNCIA
# ============================================================

def start_http_server(port=8080):
    """
    Inicia o servidor HTTP (sem SSL).
    
    Args:
        port: Porta para escuta (8080 por defeito)
    """
    start_web_server(port=port, use_https=False)


def start_https_server(port=8443, cert_path="certs"):
    """
    Inicia o servidor HTTPS com certificado autoassinado.
    
    Args:
        port: Porta para escuta (8443 por defeito)
        cert_path: Caminho para a pasta dos certificados
    """
    start_web_server(port=port, use_https=True, cert_path=cert_path)