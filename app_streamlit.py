import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model_klasifikasi_level_coding.joblib")

st.set_page_config (
page_title = "Model Klasifikasi Level Coding"
)

st.title("Klasifikasi Level Coding")

hours_coding_daily = st.slider ("hours coding daily", 1.0, 3.20, 6.0)
typing_speed = st.slider ("typing speed", 20.0, 38.5, 65.0)
preferred_language = st.pills ("preferred language", ["Python", "C++", "Java"] , default="Java")
import_usage = st.pills("import usage", ["Yes", "No"], default = "No")
oop_usage= st.pills ("oop usage", ["Yes", "No"], default="Yes")

if st.button ("prediksi", type="primary") :
	data_baru = pd.DataFrame([[hours_coding_daily,preferred_language, 	typing_speed,import_usage,oop_usage]], 
        columns=["hours_coding_daily",	"preferred_language",	"typing_speed",	"import_usage",	"oop_usage"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.success(f"model memprediksi {prediksi} dengan tingkat keyakunan 	{presentase*100:.2f}")

st.divider()