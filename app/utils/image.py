import numpy as np
import cv2

def hex_to_frame(hex_string):
    try:
        img_bytes = bytes.fromhex(hex_string)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return frame
    except Exception as e:
        print('Erro a converter frame:', e)
        return None
