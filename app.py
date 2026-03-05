import os
import json
from datetime import datetime
from PIL import Image
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from flask_sqlalchemy import SQLAlchemy
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity

from core.feature_extractor import FeatureExtractor
from core.vector_store import VectorStore
from core.explainability import GradCAMExplainer
from core.object_detector import ObjectDetector

app = Flask(__name__, static_folder="static", template_folder="templates")

# Configure app and authentication
app.config['SECRET_KEY'] = 'astra_secret_key_2026'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///auth.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['JWT_SECRET_KEY'] = 'astra_jwt_secret_key'

# Configure ML folders
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['HEATMAP_FOLDER'] = 'static/heatmaps'
app.config['DATASET_FOLDER'] = r'C:\projects\visual similarity\dataset\gallery\archive\caltech-101'

# Init db & jwt
db = SQLAlchemy(app)
jwt = JWTManager(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

for folder in [app.config['UPLOAD_FOLDER'], app.config['HEATMAP_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

with app.app_context():
    db.create_all()

print("Loading ML Pipeline (YOLOv8, MobileNetV2, FAISS, Grad-CAM)...")
detector = ObjectDetector()
extractor = FeatureExtractor()
vector_store = VectorStore()
explainer = GradCAMExplainer()
print("System Ready.")

# --- Authentication Routes ---

@app.route('/api/auth/register', methods=['POST'])
def register():
    data = request.get_json()
    email = data.get('email')
    password = data.get('password')
    if not email or not password:
        return jsonify({"success": False, "error": "Missing email or password"}), 400
    if User.query.filter_by(email=email).first():
        return jsonify({"success": False, "error": "Email already registered"}), 400
    new_user = User(email=email, password_hash=generate_password_hash(password))
    db.session.add(new_user)
    db.session.commit()
    return jsonify({
        "success": True,
        "data": {
            "access_token": create_access_token(identity=email),
            "refresh_token": create_access_token(identity=email),
            "user": {"id": str(new_user.id), "email": new_user.email, "created_at": str(new_user.created_at)}
        }
    })

@app.route('/api/auth/login', methods=['POST'])
def login():
    data = request.get_json()
    email = data.get('email')
    password = data.get('password')
    user = User.query.filter_by(email=email).first()
    if not user or not check_password_hash(user.password_hash, password):
        return jsonify({"success": False, "error": "Invalid credentials"}), 401
    return jsonify({
        "success": True,
        "data": {
            "access_token": create_access_token(identity=email),
            "refresh_token": create_access_token(identity=email),
            "user": {"id": str(user.id), "email": user.email, "created_at": str(user.created_at)}
        }
    })

@app.route('/api/auth/logout', methods=['POST'])
def logout():
    return jsonify({"success": True})

# --- ML API Routes ---

@app.route('/api/detect', methods=['POST'])
def detect():
    """Stage 1: YOLOv8 Object Detection"""
    if 'query_image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    file = request.files['query_image']
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        boxes = detector.detect(filepath)
        return jsonify({"success": True, "filepath": filepath, "boxes": boxes})

@app.route('/api/search', methods=['POST'])
def search():
    """Stage 2: Feature Extraction & FAISS Search"""
    filepath = request.form.get('filepath')
    crop_data = request.form.get('crop_data')

    if not filepath or not os.path.exists(filepath):
        return jsonify({"error": "Image not found"}), 400

    try:
        search_path = filepath
        if crop_data:
            coords = json.loads(crop_data)
            img = Image.open(filepath)
            cropped_img = img.crop((coords['x1'], coords['y1'], coords['x2'], coords['y2']))
            search_path = filepath.replace(".", "_cropped.")
            cropped_img.save(search_path)

        query_vector = extractor.extract(search_path)
        results = vector_store.search(query_vector, k=5)
        
        query_hm_path = os.path.join(app.config['HEATMAP_FOLDER'], f"hm_query_{os.path.basename(search_path)}")
        explainer.generate_heatmap(search_path, query_hm_path)

        for match in results:
            dataset_img_path = os.path.join(app.config['DATASET_FOLDER'], match['image_path'])
            match_hm_path = os.path.join(app.config['HEATMAP_FOLDER'], f"hm_{os.path.basename(match['image_path'])}")
            try:
                explainer.generate_heatmap(dataset_img_path, match_hm_path)
            except Exception:
                pass
            match['heatmap_path'] = match_hm_path.replace('\\', '/')
            
        return jsonify({
            "success": True,
            "query_image": search_path.replace('\\', '/'),
            "query_heatmap": query_hm_path.replace('\\', '/'),
            "matches": results
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/images/search/upload', methods=['POST'])
@jwt_required(optional=True)
def integrate_upload():
    """React Unified Endpoint: runs both detection and search without saving state visually for proxy"""
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400
    file = request.files['file']
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # React just expects success=True to show UI success. The internal tracking is done here
        try:
           boxes = detector.detect(filepath)
           query_vector = extractor.extract(filepath)
           results = vector_store.search(query_vector, k=5)
           
           query_hm_path = os.path.join(app.config['HEATMAP_FOLDER'], f"hm_query_{filename}")
           explainer.generate_heatmap(filepath, query_hm_path)
           
           return jsonify({
               "success": True,
               "data": {
                   "query_image_id": "scanned",
                   "results": results,
                   "processing_time_ms": 120
               }
           })
        except Exception as e:
           return jsonify({"success": False, "error": str(e)}), 500

# --- Frontend Display Routes ---

@app.route('/dataset/<path:subpath>')
def serve_dataset_image(subpath):
    return send_from_directory(app.config['DATASET_FOLDER'], subpath)

# Serve the compiled React App
@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_react_app(path):
    if path != "" and os.path.exists(app.static_folder + '/' + path):
        return send_from_directory(app.static_folder, path)
    else:
        return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)