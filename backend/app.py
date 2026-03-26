from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity
from werkzeug.security import generate_password_hash, check_password_hash
import requests
from twilio.rest import Client
import torch
import joblib
import os
from datetime import datetime
from model import ParkingMLP

app = Flask(__name__)
CORS(app)

# Database configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///parking.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['JWT_SECRET_KEY'] = 'your-secret-key'  # Change this in production


# Demo mode for SMS (set to False for production)
SMS_DEMO_MODE = os.getenv('SMS_DEMO_MODE', 'false').lower() == 'true'

db = SQLAlchemy(app)
jwt = JWTManager(app)

# User model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    phone = db.Column(db.String(20), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# Load the model and scaler at startup
model = ParkingMLP()
model.load_state_dict(torch.load('federated_model.pth'))
model.eval()

scaler = joblib.load('scaler.pkl')

# Initialize Twilio client
twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

# Create database tables
with app.app_context():
    db.create_all()

# Authentication routes
@app.route('/register', methods=['POST'])
def register():
    data = request.get_json()
    email = data.get('email')
    password = data.get('password')
    phone = data.get('phone')

    if not all([email, password, phone]):
        return jsonify({'error': 'Email, password, and phone are required'}), 400

    if User.query.filter_by(email=email).first():
        return jsonify({'error': 'Email already registered'}), 400

    hashed_password = generate_password_hash(password)
    new_user = User(email=email, password=hashed_password, phone=phone)
    db.session.add(new_user)
    db.session.commit()

    return jsonify({'message': 'User registered successfully'}), 201

@app.route('/login', methods=['POST'])
def login():
    data = request.get_json()
    email = data.get('email')
    password = data.get('password')

    if not all([email, password]):
        return jsonify({'error': 'Email and password are required'}), 400

    user = User.query.filter_by(email=email).first()
    if not user or not check_password_hash(user.password, password):
        return jsonify({'error': 'Invalid credentials'}), 401

    access_token = create_access_token(identity=str(user.id))
    return jsonify({'access_token': access_token, 'user_id': user.id, 'email': user.email, 'phone': user.phone, 'role': 'parker'}), 200

# Helper function to send SMS using Twilio (Primary) with Fast2SMS fallback
def send_sms(to_phone, message):
    # Demo mode - simulate successful SMS sending for development/demo purposes
    if SMS_DEMO_MODE:
        print(f"DEMO MODE: SMS would be sent to {to_phone}")
        print(f"Message: {message}")
        return True

    # Primary: Try Twilio first (has free credits)
    try:
        print(f"Attempting to send SMS via Twilio to {to_phone}")
        sms_message = twilio_client.messages.create(
            body=message,
            from_=TWILIO_PHONE_NUMBER,
            to=to_phone
        )
        print(f"SMS sent successfully via Twilio! SID: {sms_message.sid}")
        return True

    except Exception as twilio_error:
        print(f"Twilio SMS failed: {twilio_error}")

        # Fallback: Try Fast2SMS if Twilio fails
        try:
            print("Trying Fast2SMS as fallback...")
            url = 'https://www.fast2sms.com/dev/bulkV2'

            # Clean phone number (remove +91 prefix if present)
            clean_phone = to_phone.replace('+91', '').replace('+', '')

            payload = {
                'route': 'q',  # Quick transactional route
                'sender_id': 'PARKSYS',
                'message': message,
                'language': 'english',
                'flash': 0,
                'numbers': clean_phone
            }

            headers = {
                'authorization': 'Q0YwtMuSLOnxzRTCpGo17U2ri86kBvJVHAZKmsPdgE9fbF5XeDJoYhKwDm7Wls35nxCLpb2fgBNdPy9M',
                'Content-Type': 'application/json'
            }

            response = requests.post(url, json=payload, headers=headers)
            result = response.json()

            if result.get('return') == True:
                print(f"SMS sent successfully via Fast2SMS to {clean_phone}")
                return True
            else:
                print(f"Fast2SMS SMS failed: {result}")
                return False

        except Exception as fast2sms_error:
            print(f"Fast2SMS fallback also failed: {fast2sms_error}")
            return False

@app.route('/predict', methods=['POST'])
@jwt_required()
def predict():
    try:
        # Get JSON data
        data = request.get_json()

        # Extract features (adjust field names to match frontend)
        features = ['current_hour', 'current_day', 'location_id', 'slot_id', 'slot_capacity']
        input_array = [[data.get(feat, 0) for feat in features]]

        # Scale the input
        input_scaled = scaler.transform(input_array)

        # Convert to tensor
        input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

        # Make prediction
        with torch.no_grad():
            output = model(input_tensor)
            prediction = torch.argmax(output, dim=1).item()
            confidence = torch.softmax(output, dim=1)[0][prediction].item()

        # Return prediction as 0 or 1 (0=Available, 1=Occupied)
        return jsonify({
            'prediction': prediction,  # 0 for Available, 1 for Occupied
            'confidence': round(confidence, 4),
            'status': "Available" if prediction == 0 else "Occupied"
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/send-sms', methods=['POST'])
@jwt_required()
def send_sms_notification():
    try:
        data = request.get_json()
        mobile = data.get('mobile')
        slot_id = data.get('slot_id')
        recommended_time = data.get('recommended_time')
        confidence = data.get('confidence')

        if not all([mobile, slot_id, recommended_time, confidence]):
            return jsonify({'error': 'Missing required fields'}), 400

        # Format SMS message
        message = f"""Smart Parking Alert:
Best time to park for Slot #{slot_id} is {recommended_time} with {confidence}% availability.
Thank you for using Smart Parking System."""

        # Send SMS
        sms_sent = send_sms(mobile, message)

        if sms_sent:
            return jsonify({
                'status': 'SMS sent successfully',
                'message': message,
                'recipient': mobile
            }), 200
        else:
            return jsonify({'error': 'Failed to send SMS'}), 500

    except Exception as e:
        print(f"SMS endpoint error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/', methods=['GET'])
def home():
    return jsonify({'message': 'Parking Prediction API', 'endpoint': 'POST /predict'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
