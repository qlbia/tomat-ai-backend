import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import io
import cv2
import numpy as np

app = Flask(__name__)
# Enable CORS for Next.js (usually runs on port 3000)
CORS(app, resources={r"/*": {"origins": "*"}})

# Limit upload size in Flask to 10MB
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({"error": "Ukuran file terlalu besar. Maksimal 10MB."}), 413

# Define model paths (using absolute paths to be safe)
RIPENESS_MODEL_PATH = r"C:\Users\Acer\OneDrive\Documents\tomato\AI-Class-Tomato\models\ripeness.pt"
DISEASE_MODEL_PATH = r"C:\Users\Acer\OneDrive\Documents\tomato\AI-Class-Tomato\models\disease.pt"

# Load models
print("Loading YOLO models...")
try:
    ripeness_model = YOLO(RIPENESS_MODEL_PATH)
    print("Ripeness model loaded successfully.")
except Exception as e:
    print(f"Error loading ripeness model: {e}")
    ripeness_model = None

try:
    disease_model = YOLO(DISEASE_MODEL_PATH)
    print("Disease model loaded successfully.")
except Exception as e:
    print(f"Error loading disease model: {e}")
    disease_model = None

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    try:
        # Read the image file
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        width, height = img.size
        
        # --- Image Quality Checks (Blur & Brightness) (AI-006) ---
        # Convert PIL Image to OpenCV format
        open_cv_image = np.array(img.convert('RGB')) 
        open_cv_image = open_cv_image[:, :, ::-1].copy() # Convert RGB to BGR
        gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
        
        # 1. Blur Detection using Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 2. Brightness Detection
        mean_brightness = np.mean(gray)
        
        quality_warning = None
        if laplacian_var < 60:
            quality_warning = "Gambar terdeteksi terlalu buram/blur. Harap ambil foto kembali dengan kamera stabil dan fokus yang jelas."
        elif mean_brightness < 35:
            quality_warning = "Gambar terdeteksi terlalu gelap. Harap ambil foto kembali di area dengan pencahayaan yang cukup."
        elif mean_brightness > 230:
            quality_warning = "Gambar terdeteksi terlalu terang (overexposed). Harap kurangi intensitas cahaya/flash."

        # --- YOLO Predictions with 0.55 confidence threshold ---
        conf_threshold = 0.55
        
        # 1. Predict Ripeness
        ripeness_boxes = []
        if ripeness_model:
            ripeness_results = ripeness_model.predict(img, conf=conf_threshold, verbose=False)
            if len(ripeness_results) > 0 and len(ripeness_results[0].boxes) > 0:
                for box in ripeness_results[0].boxes:
                    coords = box.xyxy[0].tolist() # [x1, y1, x2, y2]
                    conf = float(box.conf[0])
                    cls_idx = int(box.cls[0])
                    raw_label = ripeness_model.names[cls_idx]
                    
                    # Map to Indonesian
                    if raw_label.lower() == 'ripe':
                        label = "Matang"
                    elif raw_label.lower() == 'unripe':
                        label = "Mentah"
                    else:
                        label = raw_label.capitalize()
                        
                    ripeness_boxes.append({
                        "coords": coords,
                        "conf": conf,
                        "label": label
                    })
        
        # 2. Predict Disease
        disease_boxes = []
        if disease_model:
            disease_results = disease_model.predict(img, conf=conf_threshold, verbose=False)
            if len(disease_results) > 0 and len(disease_results[0].boxes) > 0:
                for box in disease_results[0].boxes:
                    coords = box.xyxy[0].tolist() # [x1, y1, x2, y2]
                    conf = float(box.conf[0])
                    cls_idx = int(box.cls[0])
                    raw_label = disease_model.names[cls_idx]
                    
                    # Format disease label
                    label = raw_label.replace('_', ' ').title()
                    
                    disease_boxes.append({
                        "coords": coords,
                        "conf": conf,
                        "label": label,
                        "used": False
                    })
        
        # Helper to calculate Overlap Ratio (Intersection over Minimum Area)
        def get_overlap_ratio(boxA, boxB):
            xa1, ya1, xa2, ya2 = boxA
            xb1, yb1, xb2, yb2 = boxB
            
            x_left = max(xa1, xb1)
            y_top = max(ya1, yb1)
            x_right = min(xa2, xb2)
            y_bottom = min(ya2, yb2)
            
            if x_right <= x_left or y_bottom <= y_top:
                return 0.0
                
            intersection_area = (x_right - x_left) * (y_bottom - y_top)
            areaA = (xa2 - xa1) * (ya2 - ya1)
            areaB = (xb2 - xb1) * (yb2 - yb1)
            
            return intersection_area / min(areaA, areaB)
            
        detections = []
        
        # Match ripeness boxes with disease boxes
        for r_box in ripeness_boxes:
            best_d_box = None
            best_overlap = -1.0
            
            for d_box in disease_boxes:
                overlap = get_overlap_ratio(r_box["coords"], d_box["coords"])
                if overlap > 0.3 and overlap > best_overlap:
                    best_overlap = overlap
                    best_d_box = d_box
            
            if best_d_box:
                best_d_box["used"] = True
                disease_label = best_d_box["label"]
                disease_conf = best_d_box["conf"] * 100
                status = "Reject"
            else:
                disease_label = "Healthy"
                disease_conf = 100.0
                status = "Accept"
                
            # Normalize coordinates to fractions (0.0 to 1.0)
            x1, y1, x2, y2 = r_box["coords"]
            norm_x = x1 / width
            norm_y = y1 / height
            norm_w = (x2 - x1) / width
            norm_h = (y2 - y1) / height
            
            detections.append({
                "x": round(norm_x, 4),
                "y": round(norm_y, 4),
                "w": round(norm_w, 4),
                "h": round(norm_h, 4),
                "bbox": [round(norm_x, 4), round(norm_y, 4), round(norm_w, 4), round(norm_h, 4)],
                "ripeness": r_box["label"],
                "ripeness_confidence": round(r_box["conf"] * 100, 1),
                "disease": disease_label,
                "disease_confidence": round(disease_conf, 1),
                "status": status
            })
            
        # Process remaining unused disease boxes as separate detections
        for d_box in disease_boxes:
            if not d_box["used"]:
                x1, y1, x2, y2 = d_box["coords"]
                norm_x = x1 / width
                norm_y = y1 / height
                norm_w = (x2 - x1) / width
                norm_h = (y2 - y1) / height
                
                detections.append({
                    "x": round(norm_x, 4),
                    "y": round(norm_y, 4),
                    "w": round(norm_w, 4),
                    "h": round(norm_h, 4),
                    "bbox": [round(norm_x, 4), round(norm_y, 4), round(norm_w, 4), round(norm_h, 4)],
                    "ripeness": "Tidak Terdeteksi",
                    "ripeness_confidence": 0.0,
                    "disease": d_box["label"],
                    "disease_confidence": round(d_box["conf"] * 100, 1),
                    "status": "Reject"
                })
                
        # Calculate Global / Summary values for the DB
        if len(detections) > 0:
            global_status = "Reject" if any(d["status"] == "Reject" for d in detections) else "Accept"
            
            # Global ripeness: dominant ripeness
            ripeness_counts = {}
            for d in detections:
                if d["ripeness"] != "Tidak Terdeteksi":
                    ripeness_counts[d["ripeness"]] = ripeness_counts.get(d["ripeness"], 0) + 1
            
            if len(ripeness_counts) > 0:
                global_ripeness = max(ripeness_counts, key=ripeness_counts.get)
                matching_confs = [d["ripeness_confidence"] for d in detections if d["ripeness"] == global_ripeness]
                global_ripeness_conf = sum(matching_confs) / len(matching_confs)
            else:
                global_ripeness = "Tidak Terdeteksi"
                global_ripeness_conf = 0.0
                
            # Global disease: dominant disease (highest confidence among non-healthy)
            diseased_detections = [d for d in detections if d["disease"] != "Healthy"]
            if len(diseased_detections) > 0:
                highest_d = max(diseased_detections, key=lambda x: x["disease_confidence"])
                global_disease = highest_d["disease"]
                global_disease_conf = highest_d["disease_confidence"]
            else:
                global_disease = "Healthy"
                global_disease_conf = 100.0
        else:
            global_status = "Accept"
            global_ripeness = "Tidak Terdeteksi"
            global_ripeness_conf = 0.0
            global_disease = "Healthy"
            global_disease_conf = 100.0
            
        response_data = {
            "ripeness": global_ripeness,
            "ripeness_confidence": round(global_ripeness_conf, 1),
            "disease": global_disease,
            "disease_confidence": round(global_disease_conf, 1),
            "status": global_status,
            "detections": detections
        }
        
        if quality_warning:
            response_data["warning"] = quality_warning
            
        print(f"Prediction successful: {response_data}")
        return jsonify(response_data)
        
    except Exception as e:
        print(f"Prediction failed: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy", 
        "ripeness_model_loaded": ripeness_model is not None, 
        "disease_model_loaded": disease_model is not None
    })

if __name__ == '__main__':
    # Run on port 8000
    app.run(host='0.0.0.0', port=8000, debug=True)
