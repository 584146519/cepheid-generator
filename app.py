import csv
import io

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from inference import load_model, predict


st.set_page_config(page_title="Classical Cepheid Generator", layout="wide")
st.title("Classical Cepheid Generator")
st.caption("Neural network trained on a grid of theoretical pulsation models.")

model = st.cache_resource(load_model)()
with st.sidebar:
    st.header("Model parameters")
    mass = st.number_input("Mass (M☉)", 6.0, 8.0, 7.0, step=0.01, format="%.3f")
    log_luminosity = st.number_input("log₁₀(L/L☉)", 3.27, 4.12, 3.63, step=0.01, format="%.3f")
    temperature = st.number_input("Effective temperature (K)", 4200, 6000, 5200, step=10)
    hydrogen = st.number_input("Hydrogen mass fraction X", 0.69, 0.746, 0.742, step=0.001, format="%.4f")
    metals = st.number_input("Metal mass fraction Z", 0.004, 0.030, 0.008, step=0.001, format="%.4f")
    mixing_length = st.number_input("Mixing-length parameter α", 1.5, 1.7, 1.5, step=0.01, format="%.2f")
    relation = st.selectbox("Mass–luminosity relation", ("A", "B"))
    helium = 1 - hydrogen - metals
    st.caption(f"Implied helium fraction Y = {helium:.4f}")

composition_grid = np.array([(0.004, 0.25), (0.008, 0.25), (0.020, 0.28), (0.030, 0.28)])
if not np.isclose(composition_grid, [metals, helium], atol=1e-8, rtol=0).all(axis=1).any():
    st.warning("This (Z, Y) composition is outside the four compositions in the theoretical grid.")

period, curves = predict(model, [mass, log_luminosity, temperature, hydrogen, metals,
                                 mixing_length, int(relation == "B")])
phase = model["phase"]
bands = model["bands"].tolist()
band_labels = {"G_gedr3": "G", "G_BP_gedr3": "BP", "G_RP_gedr3": "RP"}
colors = ("#1F8173", "#4669BE", "#BD633B")

columns = st.columns(len(bands) + 1)
columns[0].metric("Pulsation period", f"{period:.5f} d")
for column, band, amplitude in zip(columns[1:], bands, np.ptp(curves, axis=-1)):
    column.metric(f"{band_labels.get(band, band)} amplitude", f"{amplitude:.4f} mag")

figure = go.Figure()
for band, curve, color in zip(bands, curves, colors):
    figure.add_scatter(
        x=np.r_[phase, 1.0], y=np.r_[curve, curve[0]],
        mode="lines", name=band_labels.get(band, band), line={"color": color, "width": 2.5},
        hovertemplate="%{y:.4f} mag<extra>%{fullData.name}</extra>",
    )
figure.update_layout(
    height=490, xaxis_title="Phase", yaxis_title="Magnitude (mag)",
    xaxis_range=[0, 1], yaxis_autorange="reversed", hovermode="x unified",
    legend={"orientation": "h", "xanchor": "right", "x": 1, "y": 1.10},
    margin={"t": 40, "b": 55, "l": 70, "r": 25},
)
st.plotly_chart(figure, width="stretch", config={
    "displaylogo": False,
    "toImageButtonOptions": {"filename": "cepheid_light_curves", "scale": 2},
})
st.caption("Phase zero uses the faintest G-band point in the reference grid. "
           "Amplitudes are peak-to-peak magnitudes.")

csv_buffer = io.StringIO()
writer = csv.writer(csv_buffer)
writer.writerow(["phase", "time_days", "period_days", *bands,
                 "mass_solar", "logL", "teff_K", "X", "Y", "Z", "alpha", "ML"])
for phase_value, magnitudes in zip(phase, curves.T):
    writer.writerow([phase_value, phase_value * period, period, *magnitudes,
                     mass, log_luminosity, temperature, hydrogen, round(helium, 10),
                     metals, mixing_length, relation])
st.download_button("Download light-curve CSV", csv_buffer.getvalue(),
                   file_name="cepheid_light_curves.csv", mime="text/csv", on_click="ignore")
