import pickle
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from contextlib import asynccontextmanager

# Global variable to hold the model
model_artifact = None

# New "Lifespan" logic replaces @app.on_event("startup")
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model when the app starts
    global model_artifact
    try:
        with open("model.pkl", "rb") as f:
            model_artifact = pickle.load(f)
        print("Model loaded successfully via Lifespan.")
    except Exception as e:
        print(f"Error loading model: {e}")
    
    yield  # The application runs here
    
    # (Optional) Code to run on shutdown goes here
    print("Shutting down inference service...")
    model_artifact = None

# Initialize the app with the lifespan parameter
app = FastAPI(lifespan=lifespan)

class IrisInput(BaseModel):
    features: list 

@app.post("/predict")
def predict(input_data: IrisInput):
    if model_artifact is None:
        return {"error": "Model not loaded"}

    model = model_artifact["model"]
    class_names = model_artifact["class_names"]
    
    # Prepare data
    data = np.array(input_data.features).reshape(1, -1)
    
    # Predict
    prediction_index = model.predict(data)[0]
    confidence = max(model.predict_proba(data)[0])
    
    return {
        "predicted_class": class_names[prediction_index],
        "confidence": float(confidence),
        "input_received": input_data.features
    }

if __name__ == "__main__":
    import uvicorn
    # This actually starts the server
    uvicorn.run(app, host="0.0.0.0", port=8001)
# Command to run: 
# python -m uvicorn inference_service:app --host 0.0.0.0 --port 8001