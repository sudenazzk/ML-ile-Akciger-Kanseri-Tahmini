from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import io
import base64
import numpy as np
import cv2

app = Flask(__name__)
CORS(app)

model = YOLO("models/best.pt")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files['file']
        image = Image.open(file.stream).convert("RGB")
        img_np = np.array(image)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        results = model.predict(source=img_np, imgsz=640, conf=0.5)
        r = results[0]

        mask_info = []

        if r.masks is not None:
            masks = r.masks.data.cpu().numpy()
            for mask in masks:
                mask_uint8 = (mask * 255).astype(np.uint8)
                mask_resized = cv2.resize(mask_uint8, (img_bgr.shape[1], img_bgr.shape[0]))

                # 2. div overlay
                overlay = np.zeros_like(img_bgr)
                overlay[:, :, 0] = 255  # mavi
                alpha = 0.4
                img_bgr[mask_resized > 127] = cv2.addWeighted(
                    img_bgr[mask_resized > 127], 1 - alpha, overlay[mask_resized > 127], alpha, 0
                )

                # mask oranı 0-1
                ratio = round(np.sum(mask_resized > 127) / mask_resized.size, 2)

                # 3. div için beyaz arka planlı segment
                white_bg = np.ones_like(img_bgr) * 255
                white_bg[mask_resized > 127] = img_bgr[mask_resized > 127]
                masked_rgb = cv2.cvtColor(white_bg, cv2.COLOR_BGR2RGB)
                pil_mask = Image.fromarray(masked_rgb)
                buf = io.BytesIO()
                pil_mask.save(buf, format="PNG")
                mask_img_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

                mask_info.append({
                    "image": mask_img_b64,
                    "mask_array": mask_resized.tolist(),
                    "ratio": ratio
                })

        # 2. div sonucu
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_result = Image.fromarray(img_rgb)
        buf = io.BytesIO()
        pil_result.save(buf, format="PNG")
        result_base64 = base64.b64encode(buf.getvalue()).decode()

        return jsonify({
            "result_image": f"data:image/png;base64,{result_base64}",
            "masks": mask_info
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)







# from flask import Flask, request, jsonify
# from flask_cors import CORS
# from ultralytics import YOLO
# from PIL import Image
# import numpy as np
# import io
# import base64

# app = Flask(__name__)
# CORS(app)

# # Modeli yükle
# model = YOLO("yolov8n-seg.pt")  # Senin model yolunu yaz

# @app.route("/predict", methods=["POST"])
# def segment():
#     file = request.files["file"]
#     img = Image.open(file.stream).convert("RGB")

#     # YOLO ile tahmin
#     results = model.predict(img)

#     # Segment maskesi al
#     mask = results[0].masks.data[0].cpu().numpy()  # İlk objeyi alıyoruz
#     mask = (mask * 255).astype(np.uint8)

#     # Orijinal resmi numpy'a çevir
#     img_np = np.array(img)

#     # Maskeyi 3 kanallı hale getir
#     mask_3ch = np.stack([mask, mask, mask], axis=-1)

#     # Arka plan beyaz, obje orijinal
#     segmented = np.where(mask_3ch > 0, img_np, 255)

#     # PIL objesi yap
#     seg_img = Image.fromarray(segmented)

#     # Base64’e çevir
#     buffered = io.BytesIO()
#     seg_img.save(buffered, format="PNG")
#     seg_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

#     return jsonify({"segmented": seg_str})


# if __name__ == "__main__":
#     app.run(debug=True)


# from flask import Flask, request, jsonify
# from flask_cors import CORS
# from ultralytics import YOLO
# from PIL import Image
# import numpy as np
# import io
# import base64
# import cv2

# app = Flask(__name__)
# CORS(app)

# # Eğitilmiş modelin yolunu belirt
# model = YOLO("last.pt")

# def pil_to_array(image):
#     return np.array(image.convert("RGB"))

# def array_to_base64(img_array):
#     img_pil = Image.fromarray(img_array.astype(np.uint8))
#     buffer = io.BytesIO()
#     img_pil.save(buffer, format="PNG")
#     return base64.b64encode(buffer.getvalue()).decode("utf-8")

# @app.route("/predict", methods=["POST"])
# def predict():
#     if "image" not in request.files:
#         return jsonify({"error": "No image file provided"}), 400

#     # Görüntüyü al ve numpy array'e çevir
#     img_file = request.files["image"]
#     img = Image.open(img_file)
#     img_array = pil_to_array(img)
    
#     # Model tahmini
#     results = model.predict(img_array)
    
#     # Segment maskesi al (ilk sonuç)
#     mask = results[0].masks.data[0]  # Eğer maskesiz model ise bu satır değişir
#     mask_3c = np.stack([mask]*3, axis=-1)  # 3 kanal yapmak
    
#     # Maskeyi görüntü boyutuna yeniden boyutlandır
#     mask_resized = cv2.resize(mask_3c, (img_array.shape[1], img_array.shape[0]))
    
#     # Eğer mask uint8 ise 0-1 aralığına getir
#     if mask_resized.max() > 1:
#         mask_resized = mask_resized / 255.0

#     # Maskeyi görüntüye uygula
#     masked_img = (img_array * mask_resized).astype(np.uint8)
    
#     # Base64 formatına çevir ve gönder
#     encoded_img = array_to_base64(masked_img)
    
#     return jsonify({"masked_image": encoded_img})

# if __name__ == "__main__":
#     app.run(debug=True)
