# import traceback
# from fastapi import FastAPI
# from pydantic import BaseModel
# from fastapi.middleware.cors import CORSMiddleware
# import pickle
# import pandas as pd
# import json

# app = FastAPI()

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# with open("LGBM_best_model.pkl", "rb") as f:
#     model = pickle.load(f)

# # Modelin eğitiminde kullanılan tam feature listesi (one-hot sonrası sütun isimleri)
# with open("feature_columns.json", "r") as f:
#     FEATURE_COLUMNS = json.load(f)  # örn: ["age", "bmi", "gender_Male", "gender_Female", ..., "treatment_type_Radiation"]

# print("Eğitim feature kolonları:", FEATURE_COLUMNS)
# print("Gelen veri kolonları:", df.columns.tolist())

# class PatientData(BaseModel):
#     age: float
#     gender: str
#     cancer_stage: str
#     family_history: str
#     smoking_status: str
#     bmi: float
#     cholesterol_level: str
#     hypertension: str
#     asthma: str
#     cirrhosis: str
#     other_cancer: str
#     treatment_type: str

# @app.post("/predict")
# async def predict(data: PatientData):
#     try:
#         # Gelen datayı dict e çevir
#         input_dict = data.dict()
#         print(dict)
#         # DataFrame oluştur
#         df = pd.DataFrame([input_dict])

#         # One-hot encoding yapılacak sütunlar
#         categorical_cols = ['gender', 'cancer_stage', 'family_history', 'smoking_status', 
#                             'cholesterol_level', 'hypertension', 'asthma', 'cirrhosis', 
#                             'other_cancer', 'treatment_type']
        

#         # One-hot encoding uygula
#         df = pd.get_dummies(df, columns=categorical_cols)

#         # Modelin beklediği tüm sütunları oluştur, eksik olanlara 0 ata
#         for col in FEATURE_COLUMNS:
#             if col not in df.columns:
#                 df[col] = 0

#         # Sütun sırasını modele göre ayarla
#         df = df[FEATURE_COLUMNS]

#         # Tahmin yap
#         prediction = model.predict(df)[0]

#         # Tahmin sonucunu metne çevir
#         result_text = "Var" if prediction == 1 else "Yok"

#         return {"prediction": str(prediction), "result": result_text}


#     except Exception as e:
#         traceback.print_exc()
#         return {"error": str(e)}




# PowerShell ile POST isteği örneği
# $body = @{
#     age = 45
#     gender = "Male"
#     cancer_stage = "Stage IV"
#     family_history = "Yes"
#     smoking_status = "Former Smoker"
#     bmi = 27.5
#     cholesterol_level = "Normal"
#     hypertension = "No"
#     asthma = "No"
#     cirrhosis = "No"
#     other_cancer = "No"
#     treatment_type = "Radiation"
# } | ConvertTo-Json

# Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method POST -ContentType "application/json" -Body $body




#uvicorn main:app --reload










# # backend.py
# from fastapi import FastAPI
# from fastapi.middleware.cors import CORSMiddleware
# import joblib
# import pandas as pd

# app = FastAPI()

# # CORS (frontend erişimi için)
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # === 1. Model yükle ===
# model_bundle = joblib.load("voting_hard_compressed (4).pkl")  # senin pkl dosyan
# model = model_bundle["model"]
# scaler = model_bundle["scaler"]
# FEATURE_COLUMNS = model_bundle["features"]

# # LabelEncode mapleri
# LABEL_MAP = {
#     "gender": {"Male": 1, "Female": 0},
#     "family_history": {"Yes": 1, "No": 0}
# }

# @app.post("/predict")
# def predict(data: dict):
#     try:
#         # 1. DataFrame oluştur
#         df = pd.DataFrame([data])

#         # 2. LabelEncode kolonlarını sayıya çevir
#         for col, mapping in LABEL_MAP.items():
#             if col in df.columns:
#                 df[col] = df[col].map(mapping)

#         # 3. Kalan kategorik kolonları one-hot encode
#         df = pd.get_dummies(df)

#         # 4. Eksik kolonları ekle
#         for col in FEATURE_COLUMNS:
#             if col not in df.columns:
#                 df[col] = 0

#         # 5. Kolonları sırala
#         df = df[FEATURE_COLUMNS]

#         # 6. Ölçekle
#         df_sc = scaler.transform(df)

#         # 7. Tahmin
#         prediction = model.predict(df_sc)[0]
#         result_text = "Var" if int(prediction) == 1 else "Yok"

#         return {"prediction": int(prediction), "result": result_text}

#     except Exception as e:
#         return {"error": str(e), "prediction": None, "result": None}

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import json

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Model yükle ===
model_bundle = joblib.load("voting_hard_compressed (4).pkl")  # senin pkl dosyan
model = model_bundle["model"]
scaler = model_bundle["scaler"]
FEATURE_COLUMNS = model_bundle["features"]

# LabelEncode mapping
LABEL_MAP = {
    "gender": {"Male": 1, "Female": 0},
    "family_history": {"Yes": 1, "No": 0},
    "smoking_status": {"Never":0, "Former":1, "Passive Smoker":2},
    "cholesterol_level": {"Normal":0, "Borderline":1, "High":2},
    "hypertension": {"No":0, "Yes":1},
    "asthma": {"No":0, "Yes":1},
    "cirrhosis": {"No":0, "Yes":1},
    "other_cancer": {"No":0, "Yes":1}
}

@app.post("/predict")
def predict(data: dict):
    try:
        # 1. LabelEncode kolonlarını sayıya çevir
        for col, mapping in LABEL_MAP.items():
            if col in data:
                data[col] = mapping.get(data[col], 0)

        # 2. DataFrame oluştur
        df = pd.DataFrame([data])

        # 3. One-hot için get_dummies
        df = pd.get_dummies(df)

        # 4. Eksik kolonları feature_columns'a göre ekle
        for col in FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = 0

        # 5. Kolonları sırala
        df = df[FEATURE_COLUMNS]

        # 6. Debug: gelen verileri görebilirsin
        print("Backend df:", df)

        # 7. Ölçekle
        df_sc = scaler.transform(df)

        # 8. Tahmin
        prediction = model.predict(df_sc)[0]
        result_text = "Var" if int(prediction) == 1 else "Yok"

        return {"prediction": int(prediction), "result": result_text}

    except Exception as e:
        return {"error": str(e), "prediction": None, "result": None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
