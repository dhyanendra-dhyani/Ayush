# Leakage Guard Report

**Target column**: `Disease`

**Columns dropped**: 7

**Remaining features**: 26


## Dropped Columns

| Column | Detector | Reason |
|--------|----------|--------|
| `Diagnosis & Tests` | A: Name-based blocker | Column name contains 'diagnosis' — likely encodes target or future info |
| `Duration of Treatment` | A: Name-based blocker | Column name contains 'duration' — likely encodes target or future info |
| `Herbal/Alternative Remedies` | A: Name-based blocker | Column name contains 'herb' — likely encodes target or future info |
| `Ayurvedic Herbs` | A: Name-based blocker | Column name contains 'herb' — likely encodes target or future info |
| `Formulation` | A: Name-based blocker | Column name contains 'formulation' — likely encodes target or future info |
| `Yoga & Physical Therapy` | A: Name-based blocker | Column name contains 'therapy' — likely encodes target or future info |
| `Hindi Name` | C: Mutual information screening | Normalized MI=1.000 (raw=3.585) — extremely high association with target |

## Remaining Features

- `Marathi Name`
- `Symptoms`
- `Symptom Severity`
- `Medical History`
- `Current Medications`
- `Risk Factors`
- `Environmental Factors`
- `Sleep Patterns`
- `Stress Levels`
- `Physical Activity Levels`
- `Family History`
- `Dietary Habits`
- `Allergies (Food/Env)`
- `Seasonal Variation`
- `Age Group`
- `Gender`
- `Occupation and Lifestyle`
- `Cultural Preferences`
- `Doshas`
- `Constitution/Prakriti`
- `Diet and Lifestyle Recommendations`
- `Medical Intervention`
- `Prevention`
- `Prognosis`
- `Complications`
- `Patient Recommendations`