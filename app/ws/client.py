import asyncio
import websockets
import json
import ssl
import cv2

from app.utils.image import hex_to_frame
from app.yolo.detector import YoloDetector

WS_URL = 'wss://192.168.1.188:3001'  # ALTERAR ISTO

class WSClient:
    def __init__(self):
        self.detector = YoloDetector()
        self.ssl = ssl._create_unverified_context()

    async def loop(self):
        async with websockets.connect(WS_URL, ssl=self.ssl) as ws:
            print('Ligado ao servidor')

            await ws.recv()

            while True:
                await ws.send(json.dumps({'type': 'request_frame'}))

                data = json.loads(await ws.recv())

                if 'image_data' not in data:
                    continue

                frame = hex_to_frame(data['image_data'])

                if frame is None:
                    continue

                results = self.detector.detect(frame)
                annotated = self.detector.draw(results)

                cv2.imshow('YOLO', annotated)
                if cv2.waitKey(1) == 27:
                    break

    def run(self):
        asyncio.run(self.loop())
