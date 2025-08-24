# import pickle
# import pandas as pd
# import json

# with open("LGBM_best_model.pkl", "rb") as f:
#     model = pickle.load(f)

# with open("feature_columns.json", "r", encoding="utf-8") as f:
#     FEATURE_COLUMNS = json.load(f)

# # Model için boş bir satır oluştur
# import numpy as np
# dummy = pd.DataFrame(np.zeros((1, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)

# # Tahmin yap
# print("Dummy tahmin:", model.predict(dummy))

# # Buraya gerçek bir örnek gir (feature kolonlarına göre düzenle)
# real_example = dummy.copy()
# real_example['age'] = 60  # yaşı örnek verdim
# # Buraya diğer featureları da uygun şekilde ekle

# print("Örnek tahmin:", model.predict(real_example))


import requests
import json

# Backend URL
url = "http://127.0.0.1:8000/predict"

# Test senaryoları
test_senaryolari = [
    {"age":30, "gender":"Male", "cancer_stage":"Stage I", "family_history":"No",
     "smoking_status":"Never", "bmi":22, "cholesterol_level":"Normal", "hypertension":"No",
     "asthma":"No", "cirrhosis":"No", "other_cancer":"No", "treatment_type":""},

    {"age":65, "gender":"Female", "cancer_stage":"Stage III", "family_history":"Yes",
     "smoking_status":"Former", "bmi":28, "cholesterol_level":"High", "hypertension":"Yes",
     "asthma":"Yes", "cirrhosis":"No", "other_cancer":"Yes", "treatment_type":"Chemotherapy"},

    {"age":50, "gender":"Male", "cancer_stage":"Stage II", "family_history":"Yes",
     "smoking_status":"Former", "bmi":25, "cholesterol_level":"Borderline", "hypertension":"No",
     "asthma":"No", "cirrhosis":"No", "other_cancer":"No", "treatment_type":""},

    {"age":40, "gender":"Female", "cancer_stage":"Stage IV", "family_history":"No",
     "smoking_status":"Passive Smoker", "bmi":30, "cholesterol_level":"High", "hypertension":"Yes",
     "asthma":"No", "cirrhosis":"Yes", "other_cancer":"Yes", "treatment_type":"Surgery"},

    {"age":25, "gender":"Male", "cancer_stage":"Stage I", "family_history":"No",
     "smoking_status":"Never", "bmi":20, "cholesterol_level":"Normal", "hypertension":"No",
     "asthma":"No", "cirrhosis":"No", "other_cancer":"No", "treatment_type":""}
]

# Testi çalıştır
for i, data in enumerate(test_senaryolari):
    response = requests.post(url, headers={"Content-Type": "application/json"}, data=json.dumps(data))
    if response.ok:
        result = response.json()
        print(f"--- Senaryo {i+1} ---")
        print("Girdi:", data)
        print("Tahmin:", result["prediction"], "=>", result["result"])
    else:
        print(f"Senaryo {i+1} hata:", response.text)
