import os
import cv2
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app) # FlutterFlow থেকে এক্সেস করার জন্য জরুরি

def get_laplacian_variance(video_path):
    cap = cv2.VideoCapture(video_path)
    variances = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        variances.append(lap_var)
    cap.release()
    return np.mean(variances) if variances else 0

@app.route('/detect', methods=['POST'])
def detect():
    if 'video' not in request.files:
        return jsonify({"error": "No video uploaded"}), 400
    
    video = request.files['video']
    path = "temp_video.mp4"
    video.save(path)
    
    avg_variance = get_laplacian_variance(path)
    os.remove(path)
    
    # তোমার রিসার্চের থ্রেশহোল্ড ৬৩৮.৭৮ ব্যবহার করা হয়েছে
    threshold = 638.78
    status = "Real" if avg_variance > threshold else "Fake"
    
    return jsonify({
        "status": status,
        "score": round(avg_variance, 2),
        "threshold": threshold
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
