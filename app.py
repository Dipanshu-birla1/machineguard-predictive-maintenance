import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

st.set_page_config(
    page_title="MachineGuard AI",
    page_icon="⚙️",
    layout="wide"
)


@st.cache_data
def make_data(n=6000, seed=42):
    r = np.random.default_rng(seed)

    temperature = r.normal(72, 11, n).clip(35, 125)
    vibration = r.gamma(2.2, 1.8, n).clip(0.2, 16)
    pressure = r.normal(7, 1.2, n).clip(2, 12)
    rotation = r.normal(1800, 260, n).clip(800, 2800)
    humidity = r.normal(52, 15, n).clip(10, 95)
    operating_hours = r.uniform(50, 12000, n)
    maintenance = r.exponential(800, n).clip(20, 3000)

    risk = (
        0.065 * (temperature - 70)
        + 0.55 * vibration
        + 0.35 * np.abs(pressure - 7)
        + 0.0022 * np.abs(rotation - 1800)
        + 0.012 * np.maximum(humidity - 65, 0)
        + 0.00010 * operating_hours
        + 0.00035 * np.maximum(maintenance - 900, 0)
        + r.normal(0, 1.7, n)
    )

    probability = 1 / (1 + np.exp(-(risk - 5.8)))

    failure = (r.random(n) < probability).astype(int)

    return pd.DataFrame({
        "temperature": temperature,
        "vibration": vibration,
        "pressure": pressure,
        "rotation_speed": rotation,
        "humidity": humidity,
        "operating_hours": operating_hours,
        "hours_since_maintenance": maintenance,
        "failure": failure
    })


@st.cache_resource
def train():

    df = make_data()

    features = [column for column in df.columns if column != "failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        df[features],
        df["failure"],
        test_size=0.2,
        random_state=42,
        stratify=df["failure"]
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    anomaly_model = IsolationForest(
        n_estimators=200,
        contamination=0.08,
        random_state=42
    )

    anomaly_model.fit(X_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "f1": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "confusion": confusion_matrix(
            y_test,
            predictions
        )
    }

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    return (
        df,
        model,
        anomaly_model,
        metrics,
        importance,
        features
    )


df, model, anomaly_model, metrics, importance, features = train()


st.title("⚙️ MachineGuard AI")

st.caption(
    "Predictive maintenance: failure-risk prediction + sensor anomaly detection"
)


with st.sidebar:

    st.header("Machine Sensor Input")

    temperature = st.slider(
        "Temperature (°C)",
        35.0,
        125.0,
        72.0
    )

    vibration = st.slider(
        "Vibration",
        0.2,
        16.0,
        3.5
    )

    pressure = st.slider(
        "Pressure (bar)",
        2.0,
        12.0,
        7.0
    )

    rotation = st.slider(
        "Rotation Speed (RPM)",
        800,
        2800,
        1800
    )

    humidity = st.slider(
        "Humidity (%)",
        10.0,
        95.0,
        52.0
    )

    operating_hours = st.slider(
        "Operating Hours",
        50,
        12000,
        2500
    )

    maintenance = st.slider(
        "Hours Since Maintenance",
        20,
        3000,
        500
    )


input_data = pd.DataFrame([
    {
        "temperature": temperature,
        "vibration": vibration,
        "pressure": pressure,
        "rotation_speed": rotation,
        "humidity": humidity,
        "operating_hours": operating_hours,
        "hours_since_maintenance": maintenance
    }
])


risk_probability = model.predict_proba(
    input_data[features]
)[0, 1]


anomaly_result = anomaly_model.predict(
    input_data[features]
)[0]


anomaly_score = anomaly_model.decision_function(
    input_data[features]
)[0]


if risk_probability >= 0.70:
    risk_level = "HIGH RISK"

elif risk_probability >= 0.40:
    risk_level = "MEDIUM RISK"

else:
    risk_level = "LOW RISK"


col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "Failure Risk",
    f"{risk_probability * 100:.1f}%"
)


col2.metric(
    "Risk Level",
    risk_level
)


col3.metric(
    "Anomaly",
    "Detected" if anomaly_result == -1 else "Normal"
)


col4.metric(
    "Model F1",
    f"{metrics['f1']:.3f}"
)


if risk_level == "HIGH RISK":

    st.error(
        "Immediate inspection recommended."
    )

elif risk_level == "MEDIUM RISK":

    st.warning(
        "Schedule inspection and monitor sensor trends."
    )

else:

    st.success(
        "Current sensor profile indicates lower failure risk."
    )


st.write(
    f"Anomaly score: **{anomaly_score:.4f}**"
)


st.divider()


tab1, tab2, tab3 = st.tabs([
    "📈 Model Insights",
    "🚨 Anomaly Detection",
    "🧪 Evaluation"
])


with tab1:

    st.subheader("Feature Importance")

    feature_chart = px.bar(
        importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="What Influences Failure Prediction?"
    )

    st.plotly_chart(
        feature_chart,
        use_container_width=True
    )


with tab2:

    st.subheader("Sensor Anomaly Detection")

    sample = df.sample(
        700,
        random_state=7
    ).copy()

    anomaly_predictions = anomaly_model.predict(
        sample[features]
    )

    sample["Anomaly"] = pd.Series(
        anomaly_predictions,
        index=sample.index
    ).map({
        1: "Normal",
        -1: "Anomaly"
    })

    anomaly_chart = px.scatter(
        sample,
        x="temperature",
        y="vibration",
        color="Anomaly",
        size="operating_hours",
        hover_data=[
            "pressure",
            "rotation_speed",
            "failure"
        ],
        title="Detected Sensor Anomalies"
    )

    st.plotly_chart(
        anomaly_chart,
        use_container_width=True
    )


with tab3:

    st.subheader("Random Forest Evaluation")

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.3f}"
    )

    metric2.metric(
        "Precision",
        f"{metrics['precision']:.3f}"
    )

    metric3.metric(
        "Recall",
        f"{metrics['recall']:.3f}"
    )

    metric4.metric(
        "F1 Score",
        f"{metrics['f1']:.3f}"
    )


    confusion = pd.DataFrame(
        metrics["confusion"],
        index=[
            "Actual Normal",
            "Actual Failure"
        ],
        columns=[
            "Predicted Normal",
            "Predicted Failure"
        ]
    )

    st.subheader("Confusion Matrix")

    st.dataframe(
        confusion,
        use_container_width=True
    )


st.divider()


st.subheader("📦 Dataset Preview")

st.dataframe(
    df.head(20),
    use_container_width=True
)


st.caption(
    "The included data is synthetic for reproducibility. "
    "Validate on real industrial sensor data before production use."
)