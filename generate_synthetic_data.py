"""
generate_synthetic_data.py — Generate a synthetic AyurGenixAI-like dataset for pipeline testing.
Replace data/Ayurgenix_Dataset.csv with the real one from Kaggle when available.
"""

import os
import pandas as pd
import numpy as np

np.random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Disease categories aligned with Ayurveda + lifestyle focus
DISEASES = {
    # Lifestyle diseases (PS-3 aligned)
    "Hypertension": 180,
    "Obesity (Sthaulya)": 150,
    "Nephrolithiasis (Ashmari)": 100,
    "Urolithiasis": 80,
    "Kidney Stone (Mutra Ashmari)": 70,
    # Common Ayurvedic conditions
    "Jwara (Fever)": 200,
    "Amlapitta (Hyperacidity)": 160,
    "Pandu Roga (Anemia)": 120,
    "Prameha (Diabetes)": 170,
    "Sandhivata (Osteoarthritis)": 130,
    "Kushtha (Skin Disorders)": 110,
    "Shwasa (Respiratory Disorders)": 140,
    "Arsha (Hemorrhoids)": 90,
    "Grahani (IBS)": 100,
    "Vatavyadhi (Neurological)": 80,
    "Pakshaghata (Paralysis)": 60,
    "Kasa (Cough)": 120,
    "Kamala (Jaundice)": 70,
    "Udar Roga (Abdominal Disorders)": 90,
    "Hridroga (Heart Disease)": 100,
    "Shotha (Edema)": 60,
    "Rajayakshma (Tuberculosis)": 50,
    "Vatarakta (Gout)": 75,
    "Shirahshula (Headache/Migraine)": 110,
    "Unmada (Mental Disorders)": 65,
}

SYMPTOM_POOLS = {
    "Hypertension": ["headache", "dizziness", "blurred vision", "chest pain", "shortness of breath", "fatigue", "nosebleed", "anxiety"],
    "Obesity (Sthaulya)": ["weight gain", "fatigue", "joint pain", "shortness of breath", "excessive sweating", "snoring", "lethargy", "low stamina"],
    "Nephrolithiasis (Ashmari)": ["flank pain", "blood in urine", "frequent urination", "nausea", "vomiting", "painful urination", "abdominal pain", "fever"],
    "Urolithiasis": ["lower back pain", "painful urination", "blood in urine", "urinary urgency", "nausea", "groin pain", "cloudy urine"],
    "Kidney Stone (Mutra Ashmari)": ["severe colicky pain", "hematuria", "dysuria", "nausea", "vomiting", "restlessness", "frequent urination"],
    "Jwara (Fever)": ["high temperature", "body ache", "chills", "sweating", "headache", "weakness", "loss of appetite"],
    "Amlapitta (Hyperacidity)": ["burning sensation", "acid reflux", "nausea", "sour belching", "bloating", "abdominal pain", "loss of appetite"],
    "Pandu Roga (Anemia)": ["pallor", "fatigue", "weakness", "dizziness", "breathlessness", "palpitations", "brittle nails"],
    "Prameha (Diabetes)": ["excessive thirst", "frequent urination", "weight loss", "fatigue", "blurred vision", "slow healing wounds", "numbness"],
    "Sandhivata (Osteoarthritis)": ["joint pain", "stiffness", "swelling", "reduced mobility", "crepitus", "morning stiffness", "tenderness"],
    "Kushtha (Skin Disorders)": ["itching", "rash", "discoloration", "dry skin", "scaling", "burning sensation", "patches"],
    "Shwasa (Respiratory Disorders)": ["breathlessness", "wheezing", "cough", "chest tightness", "mucus", "fatigue", "anxiety"],
    "Arsha (Hemorrhoids)": ["bleeding during defecation", "pain", "itching", "swelling", "constipation", "mucus discharge"],
    "Grahani (IBS)": ["irregular bowel", "abdominal pain", "bloating", "diarrhea", "constipation", "mucus in stool", "loss of appetite"],
    "Vatavyadhi (Neurological)": ["pain", "numbness", "tingling", "muscle weakness", "tremors", "stiffness", "difficulty walking"],
    "Pakshaghata (Paralysis)": ["loss of movement", "facial droop", "speech difficulty", "numbness", "weakness", "vision changes"],
    "Kasa (Cough)": ["persistent cough", "sore throat", "chest pain", "mucus", "fever", "hoarseness", "difficulty breathing"],
    "Kamala (Jaundice)": ["yellow skin", "yellow eyes", "dark urine", "pale stool", "fatigue", "nausea", "abdominal pain"],
    "Udar Roga (Abdominal Disorders)": ["abdominal distension", "pain", "nausea", "vomiting", "loss of appetite", "constipation"],
    "Hridroga (Heart Disease)": ["chest pain", "palpitations", "breathlessness", "sweating", "dizziness", "fatigue", "edema"],
    "Shotha (Edema)": ["swelling", "pitting", "heaviness", "skin tightness", "reduced mobility", "pain"],
    "Rajayakshma (Tuberculosis)": ["chronic cough", "weight loss", "night sweats", "fever", "fatigue", "blood in sputum"],
    "Vatarakta (Gout)": ["joint pain", "swelling", "redness", "warmth", "tenderness", "limited movement", "tophi"],
    "Shirahshula (Headache/Migraine)": ["throbbing pain", "nausea", "light sensitivity", "sound sensitivity", "aura", "vomiting"],
    "Unmada (Mental Disorders)": ["anxiety", "restlessness", "insomnia", "mood swings", "confusion", "hallucinations"],
}

TREATMENTS = {
    "Hypertension": ("Sarpagandha Vati", "1 tablet twice daily", "3 months"),
    "Obesity (Sthaulya)": ("Triphala Guggulu", "2 tablets twice daily", "6 months"),
    "Nephrolithiasis (Ashmari)": ("Pashanabheda Kwatha", "30ml twice daily", "2 months"),
    "Urolithiasis": ("Gokshuradi Guggulu", "2 tablets twice daily", "3 months"),
    "Kidney Stone (Mutra Ashmari)": ("Varunadi Kwatha", "30ml twice daily", "2 months"),
    "Jwara (Fever)": ("Sudarshana Churna", "3g twice daily with honey", "7 days"),
    "Amlapitta (Hyperacidity)": ("Avipattikar Churna", "3g twice daily before meals", "1 month"),
    "Pandu Roga (Anemia)": ("Loha Bhasma", "125mg twice daily with honey", "3 months"),
    "Prameha (Diabetes)": ("Nishamalaki Churna", "3g twice daily", "6 months"),
    "Sandhivata (Osteoarthritis)": ("Yogaraja Guggulu", "2 tablets twice daily", "3 months"),
    "Kushtha (Skin Disorders)": ("Khadirarishta", "20ml twice daily after meals", "3 months"),
    "Shwasa (Respiratory Disorders)": ("Sitopaladi Churna", "3g three times daily", "1 month"),
    "Arsha (Hemorrhoids)": ("Arshoghni Vati", "2 tablets twice daily", "2 months"),
    "Grahani (IBS)": ("Kutajarishta", "20ml twice daily after meals", "2 months"),
    "Vatavyadhi (Neurological)": ("Mahayogaraja Guggulu", "2 tablets twice daily", "3 months"),
    "Pakshaghata (Paralysis)": ("Ekangaveera Rasa", "125mg twice daily", "6 months"),
    "Kasa (Cough)": ("Vasavaleha", "5g twice daily", "2 weeks"),
    "Kamala (Jaundice)": ("Arogyavardhini Vati", "2 tablets twice daily", "1 month"),
    "Udar Roga (Abdominal Disorders)": ("Hingvashtak Churna", "3g before meals", "1 month"),
    "Hridroga (Heart Disease)": ("Arjunarishta", "20ml twice daily", "3 months"),
    "Shotha (Edema)": ("Punarnava Mandura", "2 tablets twice daily", "2 months"),
    "Rajayakshma (Tuberculosis)": ("Swarna Malini Vasanta", "125mg twice daily", "6 months"),
    "Vatarakta (Gout)": ("Kaisora Guggulu", "2 tablets twice daily", "3 months"),
    "Shirahshula (Headache/Migraine)": ("Pathyadi Kwatha", "30ml twice daily", "1 month"),
    "Unmada (Mental Disorders)": ("Saraswatarishta", "20ml twice daily", "3 months"),
}

PRAKRITI = ["Vata", "Pitta", "Kapha", "Vata-Pitta", "Pitta-Kapha", "Vata-Kapha", "Tridosha"]
AGE_GROUPS = ["18-30", "31-45", "46-60", "61-75", "75+"]
GENDERS = ["Male", "Female"]


def generate():
    rows = []
    pid = 1

    for disease, count in DISEASES.items():
        symptoms_pool = SYMPTOM_POOLS.get(disease, ["general symptom 1", "general symptom 2"])
        treatment = TREATMENTS.get(disease, ("Generic Medicine", "As directed", "1 month"))

        for _ in range(count):
            n_symptoms = np.random.randint(3, min(7, len(symptoms_pool) + 1))
            selected = np.random.choice(symptoms_pool, size=n_symptoms, replace=False)
            symptom_text = ", ".join(selected)

            age_group = np.random.choice(AGE_GROUPS, p=[0.15, 0.30, 0.30, 0.20, 0.05])
            age = {
                "18-30": np.random.randint(18, 31),
                "31-45": np.random.randint(31, 46),
                "46-60": np.random.randint(46, 61),
                "61-75": np.random.randint(61, 76),
                "75+": np.random.randint(75, 91),
            }[age_group]

            rows.append({
                "Patient_ID": f"P{pid:05d}",
                "Age": age,
                "Gender": np.random.choice(GENDERS, p=[0.52, 0.48]),
                "Prakriti": np.random.choice(PRAKRITI),
                "Symptoms": symptom_text,
                "Disease_Diagnosis": disease,
                "Medicine_Name": treatment[0],
                "Dosage": treatment[1],
                "Duration": treatment[2],
                "Severity": np.random.choice(["Mild", "Moderate", "Severe"], p=[0.3, 0.5, 0.2]),
                "BMI": round(np.random.normal(25.5, 5.0), 1),
                "Blood_Pressure_Systolic": int(np.random.normal(130, 20)),
                "Blood_Pressure_Diastolic": int(np.random.normal(82, 12)),
                "Pulse_Rate": int(np.random.normal(76, 10)),
            })
            pid += 1

    df = pd.DataFrame(rows)

    # Add some realistic missingness (~2%)
    for col in ["BMI", "Pulse_Rate", "Prakriti"]:
        mask = np.random.random(len(df)) < 0.02
        df.loc[mask, col] = np.nan

    path = os.path.join(DATA_DIR, "Ayurgenix_Dataset.csv")
    df.to_csv(path, index=False)
    print(f"[SYNTH] Generated {len(df)} rows → {path}")
    print(f"[SYNTH] Diseases: {df['Disease_Diagnosis'].nunique()}")
    print(f"[SYNTH] Columns: {list(df.columns)}")
    return path


if __name__ == "__main__":
    generate()
