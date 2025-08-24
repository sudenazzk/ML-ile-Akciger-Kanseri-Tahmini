# from fastapi import FastAPI, Request
# from pydantic import BaseModel
# from fastapi.middleware.cors import CORSMiddleware
# import pickle

# app = FastAPI()

# # CORS için: frontend localhost ise izin ver
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # Prod için sadece kendi domainini yaz
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Modeli yükle
# with open('best_modell.pkl', 'rb') as f:
#     model = pickle.load(f)

# # Pydantic ile veri şeması
# class PatientData(BaseModel):
#     age: float
#     gender: str
#     cancer_stage: str
#     family_history: str
#     smoking_status: str
#     bmi: float
#     cholesterol_level: float
#     hypertension: str
#     asthma: str
#     cirrhosis: str
#     other_cancer: str
#     treatment_type: str

# @app.post("/predict")
# def predict(data: PatientData):
#     try:
#         # Buraya gerçek model tahmin kodun gelecek
#         # Örnek:
#         prediction = "High Risk"  # Sabit örnek döndür
#         return {"prediction": prediction}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))











from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pickle
import pandas as pd  # Eksikti, eklendi



from fastapi.responses import FileResponse
import os

@app.get("/")
def read_root():
    file_path = "C:/Users/bilgisayar/OneDrive/Masaüstü/ml_proje/ornek.html"
    return FileResponse(file_path)




app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modeli yükle
try:
    with open('best_modell.pkl', 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    print("Model yükleme hatası:", e)
    model = None

# Pydantic model
class PatientData(BaseModel):
    age: float
    gender: str
    cancer_stage: str
    family_history: str
    smoking_status: str
    bmi: float
    cholesterol_level: float
    hypertension: str
    asthma: str
    cirrhosis: str
    other_cancer: str
    treatment_type: str

@app.post("/predict")
def predict(data: PatientData):
    try:
        input_df = pd.DataFrame([data.dict()])
        prediction = model.predict(input_df)
        return {"prediction": int(prediction[0])}
    except Exception as e:
        print("Prediction error:", e)
        raise HTTPException(status_code=500, detail=str(e))
