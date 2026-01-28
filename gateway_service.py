import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

# The internal IP of VM 2 (Inference VM)
INFERENCE_URL = "http://192.168.56.11:8001/predict" 

class UserRequest(BaseModel):
    features: list

@app.post("/process")
async def process_request(req: UserRequest):
    async with httpx.AsyncClient() as client:
        try:
            # Forward the request to VM 2
            # CRITICAL: matches the 'features' key expected by inference_service
            response = await client.post(INFERENCE_URL, json={"features": req.features})
            
            return {
                "gateway_status": "Success",
                "model_response": response.json()
            }
        except Exception as e:
            return {"error": f"Failed to reach Inference VM: {str(e)}"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)