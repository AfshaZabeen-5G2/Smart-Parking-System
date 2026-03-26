# Smart Parking System Architecture

## Overview

The Smart Parking System is a federated learning-based intelligent parking management solution that combines IoT sensors, machine learning, and web technologies to provide real-time parking availability prediction and management.

## System Components

### 1. Data Layer
- **Synthetic Data Generation**: Creates realistic parking occupancy data using probabilistic models
- **Client Data Distribution**: Splits data by location to simulate distributed clients
- **Data Preprocessing**: Standardizes features using StandardScaler

### 2. Federated Learning Layer
- **FL Server**: Coordinates federated learning using Flower framework
- **FL Clients**: Local training nodes representing different parking locations
- **Model Aggregation**: FedAvg strategy for global model updates

### 3. Machine Learning Models
- **Neural Network Architecture**: 5-64-32-2 MLP for binary classification
- **Federated Model**: Trained across distributed clients
- **Centralized Model**: Baseline comparison using sklearn MLPClassifier

### 4. Backend Services
- **Flask API**: RESTful endpoints for prediction requests
- **Model Serving**: Loads and serves federated model with preprocessing
- **CORS Support**: Enables cross-origin requests from frontend

### 5. Frontend Interface
- **Landing Page**: User type selection (Parker/Walk-in/Organization)
- **Organization Dashboard**: 3D visualization, analytics, air quality monitoring
- **User Interfaces**: Booking, reservation, and management features

## Architecture Diagrams

### System Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Smart Parking System                     │
├─────────────────────────────────────────────────────────────┤
│  Frontend Layer                                             │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐  │
│  │   Landing Page  │  │  Organization   │  │   User      │  │
│  │                 │  │   Dashboard     │  │   Interfaces│  │
│  └─────────────────┘  └─────────────────┘  └─────────────┘  │
├─────────────────────────────────────────────────────────────┤
│  Backend Layer                                              │
│  ┌─────────────────┐                                        │
│  │   Flask API     │                                        │
│  │   Prediction    │                                        │
│  │   Service       │                                        │
│  └─────────────────┘                                        │
├─────────────────────────────────────────────────────────────┤
│  ML Layer                                                   │
│  ┌─────────────────┐  ┌─────────────────┐                   │
│  │ Federated Model │  │ Centralized     │                   │
│  │                 │  │ Model           │                   │
│  └─────────────────┘  └─────────────────┘                   │
├─────────────────────────────────────────────────────────────┤
│  Federated Learning Layer                                   │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐  │
│  │     FL Server   │  │   FL Client 1   │  │   FL Client │  │
│  │                 │  │   (Location 1)  │  │     ...     │  │
│  └─────────────────┘  └─────────────────┘  └─────────────┘  │
├─────────────────────────────────────────────────────────────┤
│  Data Layer                                                 │
│  ┌─────────────────┐  ┌─────────────────┐                   │
│  │ Synthetic Data  │  │ Client Data     │                   │
│  │ Generation      │  │ Distribution    │                   │
│  └─────────────────┘  └─────────────────┘                   │
└─────────────────────────────────────────────────────────────┘
```

### Data Flow Diagram

```
Data Generation → Data Splitting → Local Training → Model Aggregation → Global Model → Prediction API → Frontend
     ↓              ↓              ↓              ↓              ↓              ↓              ↓
  parking_data.csv  client_*.csv   FL Clients     FL Server     federated_model.pth  Flask API  Web Interface
```

### Federated Learning Workflow

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Round 1   │    │   Round 2   │    │   Round N   │
├─────────────┤    ├─────────────┤    ├─────────────┤
│ Server sends│    │ Server sends│    │ Server sends│
│ global model│    │ global model│    │ global model│
│ to clients  │    │ to clients  │    │ to clients  │
└─────┬───────┘    └─────┬───────┘    └─────┬───────┘
      │                  │                  │
      ▼                  ▼                  ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│Client trains│    │Client trains│    │Client trains│
│locally on   │    │locally on   │    │locally on   │
│local data   │    │local data   │    │local data   │
└─────┬───────┘    └─────┬───────┘    └─────┬───────┘
      │                  │                  │
      ▼                  ▼                  ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│Client sends │    │Client sends │    │Client sends │
│model updates│    │model updates│    │model updates│
│to server    │    │to server    │    │to server    │
└─────┬───────┘    └─────┬───────┘    └─────┬───────┘
      │                  │                  │
      ▼                  ▼                  ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│Server       │    │Server       │    │Server       │
│aggregates   │    │aggregates   │    │aggregates   │
│updates      │    │updates      │    │updates      │
│using FedAvg │    │using FedAvg │    │using FedAvg │
└─────────────┘    └─────────────┘    └─────────────┘
```

### Component Interaction Diagram

```
┌─────────────┐     HTTP POST /predict     ┌─────────────┐
│   Frontend  │ ─────────────────────────► │  Flask API  │
│             │                             │             │
│ - Web UI    │ ◄────────────────────────── │ - Load Model│
│ - User Input│     JSON Response           │ - Preprocess│
└─────────────┘                             │ - Predict   │
                                            └─────┬───────┘
                                                  │
                                                  │
                                            ┌─────▼───────┐
                                            │Federated    │
                                            │Model        │
                                            │(PyTorch)    │
                                            └─────────────┘
```

## Technical Specifications

### Model Architecture
- **Input Features**: hour, day, location_id, slot_id, capacity (5 features)
- **Hidden Layers**: 64 neurons, 32 neurons
- **Output**: Binary classification (occupied/available)
- **Activation**: ReLU for hidden layers, Softmax for output
- **Loss Function**: Cross-Entropy Loss
- **Optimizer**: Adam (lr=0.001)

### Federated Learning Parameters
- **Algorithm**: FedAvg
- **Number of Rounds**: 10
- **Minimum Clients**: 5 (fit + evaluate)
- **Client Fraction**: 100% (1.0)
- **Local Epochs**: 5 per round

### Data Specifications
- **Locations**: 5 parking facilities
- **Slots per Location**: 10
- **Time Period**: 30 days × 24 hours
- **Total Samples**: 36,000 (5 × 10 × 30 × 24)
- **Features**: Temporal (hour, day) + Spatial (location_id, slot_id) + Capacity
- **Target**: Binary occupancy status

### System Requirements
- **Backend**: Python 3.x, Flask, PyTorch, scikit-learn
- **Frontend**: HTML5, CSS3, JavaScript, Three.js, Chart.js
- **Federated Learning**: Flower (flwr) framework
- **Deployment**: Local development server (Flask on port 5000)

## Security and Privacy Considerations

1. **Data Privacy**: Federated learning keeps data local to clients
2. **Model Security**: Only model parameters are shared, not raw data
3. **Authentication**: JWT tokens for user sessions
4. **API Security**: CORS configuration for cross-origin requests

## Performance Metrics

- **Model Accuracy**: ~85-90% on test data
- **Training Time**: ~2-3 minutes for federated learning (10 rounds)
- **Prediction Latency**: <100ms per request
- **Scalability**: Supports multiple concurrent clients and locations
