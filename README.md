# ⚙️ MachineGuard AI

A machine-learning predictive maintenance system that estimates machine failure risk from sensor readings and detects unusual operating conditions.

## Features
- Random Forest failure-risk prediction
- Isolation Forest anomaly detection
- Feature-importance visualization
- Accuracy, precision, recall and F1 evaluation
- Interactive Streamlit dashboard
- Real-time what-if sensor analysis

## Inputs
- Temperature
- Vibration
- Pressure
- Rotation speed
- Humidity
- Operating hours
- Hours since maintenance

## Architecture
```text
Sensor Data → Feature Processing → Random Forest → Failure Risk
                         └──────→ Isolation Forest → Anomaly Detection
                                      ↓
                              Streamlit Dashboard
```

## Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## ML Approach
**Random Forest** is used for supervised binary failure prediction.

**Isolation Forest** is used for unsupervised detection of unusual sensor combinations.

## Important
The bundled dataset is synthetically generated so the project runs without downloading external data. For production, replace it with validated real machine sensor/time-series data.

## Future Improvements
- Real sensor/IoT ingestion
- Time-series feature engineering
- Model retraining pipeline
- Model drift monitoring
- REST API
- Real-time alerts
- MLflow model versioning

## Disclaimer
Educational prototype only. Do not use it for safety-critical maintenance decisions without real-world validation.
