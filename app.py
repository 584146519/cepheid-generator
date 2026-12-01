import csv
import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

from inference import load_error_model, load_model, predict, predict_errors


@st.cache_data
def load_coverage():
    with Path(__file__).with_name("grid_coverage.json").open() as source:
        return json.load(source)


def grid_weights(value, nodes):
    upper = int(np.searchsorted(nodes, value))
    if upper < len(nodes) and nodes[upper] == value:
        return [(nodes[upper], 1.0)]
    left, right = nodes[upper - 1], nodes[upper]
    fraction = (value - left) / (right - left)
    return [(left, 1 - fraction), (right, fraction)]


def tracked_value(mass, tracks, column):
    return sum(weight * np.interp(mass, points[:, 0], points[:, column])
               for points, weight in tracks)


def bounded_input(label, key, lower, upper, default, **options):
    current = st.session_state.get(key, default)
    value = max(lower, min(upper, current))
    if key in st.session_state and value != current:
        st.session_state[key] = value
    if key not in st.session_state:
        st.session_state[key] = value
    return st.number_input(label, min_value=lower, max_value=upper, key=key, **options)


def make_figure(phase, bands, curves, period, shape_error):
    figure = Figure(figsize=(7.3, 5.7), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(bands), 1, sharex=True)
    colors = ("#262626", "#2156A0", "#A83228")
    for ax, band, curve, color in zip(axes, bands, curves, colors):
        ax.plot(np.r_[phase, 1.0], np.r_[curve, curve[0]], color=color, lw=1.5)
        ax.text(.98, .88, band, transform=ax.transAxes, color=color, ha="right",
                va="top", fontsize=10, family="serif",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 2})
        ax.invert_yaxis()
        ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=9)
        ax.tick_params(which="major", length=5)
        ax.tick_params(which="minor", length=2.5)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.xaxis.set_major_locator(MultipleLocator(.2))
        ax.xaxis.set_minor_locator(AutoMinorLocator(4))
        for spine in ax.spines.values():
            spine.set_linewidth(.8)
    axes[-1].set(xlim=(0, 1), xlabel="Pulsation phase")
    figure.supylabel("Magnitude (mag)", family="serif", fontsize=11)
    figure.suptitle(f"Model light curves   |   $P = {period:.5f}$ d", family="serif", fontsize=12)
    axes[0].text(.02, .88, f"Reference ANRMSE: {shape_error:.2f}%",
                 transform=axes[0].transAxes, va="top", fontsize=9,
                 bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 2})
    png = io.BytesIO()
    figure.savefig(png, format="png", dpi=240, facecolor="white")
    return png.getvalue()


st.set_page_config(page_title="Jerry’s Classical Cepheid Generator", layout="wide")
st.html("""
<style>
.stMainBlockContainer {
    padding-top: 3.5rem;
    max-width: 1840px;
    padding-inline: clamp(1.5rem, 3vw, 3.5rem);
}
.stMainBlockContainer h1 {
    font-size: clamp(1.5rem, 5vw, 2.25rem);
    line-height: 1.15;
    padding-bottom: 0.35rem;
}
.st-key-mobile_curve_preview,
.st-key-mobile_metrics {
    display: none;
}
:is(.st-key-curve_preview, .st-key-mobile_curve_preview) [data-testid="stImage"] img {
    width: 100%;
    height: auto;
}
@media (min-width: 761px) {
    .stMainBlockContainer { padding-top: 2.5rem; }
    .st-key-generator_layout > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] {
        gap: clamp(1.25rem, 2.5vw, 2.75rem);
    }
    .st-key-generator_layout [data-testid="stColumn"]:has(.st-key-parameter_panel) {
        flex: 0 0 clamp(310px, 27vw, 405px);
    }
    .st-key-parameter_fields [data-testid="stVerticalBlock"] {
        gap: 0.5rem;
    }
    .st-key-curve_preview {
        max-width: min(100%, 1020px, max(650px, calc((100vh - 9rem) * 1.28)));
    }
}
.st-key-desktop_metrics table,
.st-key-mobile_metrics table {
    width: 100%;
}
:is(.st-key-desktop_metrics, .st-key-mobile_metrics) :is(th, td) {
    padding: 0.35rem 0.5rem;
}
:is(.st-key-desktop_metrics, .st-key-mobile_metrics) .numeric {
    text-align: right;
    white-space: nowrap;
}
@media (max-width: 760px) {
    .st-key-generator_layout [data-testid="stHorizontalBlock"] {
        flex-direction: column;
    }
    .st-key-generator_layout [data-testid="stColumn"] {
        width: 100%;
        flex: 1 1 auto;
    }
    .st-key-mobile_curve_preview,
    .st-key-mobile_metrics {
        display: flex;
    }
    .st-key-desktop_metrics,
    .st-key-curve_preview {
        display: none;
    }
    .stMainBlockContainer {
        padding-inline: 1rem;
    }
}
</style>
""")
st.title("Jerry’s Classical Cepheid Generator")
st.markdown("**Contact Jerry** · [jerr@mail.bnu.edu.cn](mailto:jerr@mail.bnu.edu.cn)")

model = st.cache_resource(load_model)()
error_model = st.cache_resource(load_error_model)()
coverage = load_coverage()
metal_nodes = sorted(float(z) for z in coverage)
mixing_nodes = [1.5, 1.7]

with st.container(key="generator_layout"):
    parameter_column, result_column = st.columns([1, 2], gap="large")

with parameter_column:
    mobile_preview = st.container(key="mobile_curve_preview")
    with st.container(key="parameter_panel"):
        parameter_panel = st.container(key="parameter_fields", border=True)

desktop_metrics = parameter_column.container(key="desktop_metrics", border=True)

with parameter_panel:
    st.subheader("Model parameters")
    interpolate = st.checkbox("Allow intermediate composition and mixing length (experimental)")
    preset_z, preset_alpha = st.session_state.get("grid_preset", (metal_nodes[1], mixing_nodes[0]))
    if interpolate:
        hydrogen_nodes = [round(1 - z - coverage[str(z)]["Y"], 4) for z in metal_nodes]
        hydrogen = st.number_input("Hydrogen mass fraction X", min(hydrogen_nodes), max(hydrogen_nodes),
                                   round(1 - preset_z - coverage[str(preset_z)]["Y"], 4),
                                   step=.0001, format="%.4f")
        metals = st.number_input("Metal mass fraction Z", metal_nodes[0], metal_nodes[-1],
                                 preset_z, step=.0001, format="%.4f")
    else:
        metals = st.selectbox(
            "Chemical composition (grid)", metal_nodes, index=metal_nodes.index(preset_z),
            format_func=lambda z: f"X = {1 - z - coverage[str(z)]['Y']:.3f}, Z = {z:.3f}",
            key="grid_composition",
        )
        hydrogen = round(1 - metals - coverage[str(metals)]["Y"], 4)

    mixing_column, relation_column = st.columns(2)
    if interpolate:
        mixing_length = mixing_column.number_input("Mixing length α", mixing_nodes[0], mixing_nodes[-1],
                                                   preset_alpha, step=.01, format="%.2f")
    else:
        mixing_length = mixing_column.selectbox("Mixing length α (grid)", mixing_nodes,
                                                index=mixing_nodes.index(preset_alpha), key="grid_mixing_length")
        st.session_state["grid_preset"] = (metals, mixing_length)
    relation = relation_column.selectbox("Mass–luminosity relation", ("A", "B"))

    composition = grid_weights(metals, metal_nodes)
    helium = 1 - hydrogen - metals
    grid_helium = sum(weight * coverage[str(z)]["Y"] for z, weight in composition)
    if interpolate and not np.isclose(helium, grid_helium, rtol=0, atol=.00005):
        st.caption("This X and Z combination is off the original composition grid. "
                   "The ranges below use Z and α as a guide.")
    st.caption(f"X = {hydrogen:.4f} · Y = {helium:.4f} · Z = {metals:.4f} · α = {mixing_length:.2f}")

    tracks = [
        (np.asarray(coverage[str(z)]["tracks"][f"{alpha}/{relation}"]), z_weight * alpha_weight)
        for z, z_weight in composition
        for alpha, alpha_weight in grid_weights(mixing_length, mixing_nodes)
    ]
    mass_min = max(points[0, 0] for points, _ in tracks)
    mass_max = min(points[-1, 0] for points, _ in tracks)
    mass_column, luminosity_column = st.columns(2)
    with mass_column:
        mass = bounded_input(f"Mass (M☉) · {mass_min:.2f}–{mass_max:.2f}", "mass",
                             mass_min, mass_max, 7.0, step=.01, format="%.3f")

    log_min = round(tracked_value(mass_min, tracks, 1), 4)
    log_max = round(tracked_value(mass_max, tracks, 1), 4)
    grid_luminosity = round(tracked_value(mass, tracks, 1), 4)
    with luminosity_column:
        log_luminosity = bounded_input(f"log₁₀(L/L☉) · {log_min:.4f}–{log_max:.4f}", "logL",
                                       log_min, log_max, grid_luminosity, step=.001, format="%.4f")
    st.caption(f"Grid relation at this mass gives log₁₀(L/L☉) = {grid_luminosity:.4f}.")

    temp_min = int(np.ceil(round(tracked_value(mass, tracks, 2), 6)))
    temp_max = int(np.floor(round(tracked_value(mass, tracks, 3), 6)))
    temperature = bounded_input(f"Effective temperature (K) · {temp_min}–{temp_max}", "teff",
                                temp_min, temp_max, 5200, step=10)
    st.caption("Temperature limits follow the selected grid relation at this mass. "
               "Between grid points, the limits are interpolated.")

    if not np.isclose(log_luminosity, grid_luminosity, atol=.00005, rtol=0):
        st.caption("The selected luminosity differs from the grid relation at this mass.")

parameters = [mass, log_luminosity, temperature, hydrogen, metals,
              mixing_length, int(relation == "B")]
period, curves = predict(model, parameters)
errors = predict_errors(error_model, parameters)
phase = model["phase"]
bands = model["bands"].tolist()
band_labels = [r"Gaia $G$", r"Gaia $G_{\mathrm{BP}}$", r"Gaia $G_{\mathrm{RP}}$"]
metric_labels = ["Gaia G", "Gaia BP", "Gaia RP"]

mean_magnitudes = curves.mean(axis=-1)
amplitudes = np.ptp(curves, axis=-1)
png = make_figure(phase, band_labels, curves, period, errors["shape_pct"])
desktop_preview = result_column.container(key="curve_preview")
for preview in (desktop_preview, mobile_preview):
    preview.image(png, width="stretch", alt="Predicted Gaia G, BP, and RP magnitudes versus pulsation phase.")

metric_rows = []
for i, (band, code) in enumerate(zip(metric_labels, ("G", "BP", "RP"))):
    amplitude_error = errors[f"amplitude_{code}_pct"]
    mean_error = errors[f"mean_mag_{code}"]
    metric_rows.append((f"{band} amplitude", f"{amplitudes[i]:.4f} mag", f"{amplitude_error:.2f}%"))
    metric_rows.append((f"{band} mean magnitude", f"{mean_magnitudes[i]:.4f} mag", f"{mean_error:.4f} mag"))
metric_rows.append(("Pulsation period", f"{period:.5f} d", f"{errors['period_d']:.4f} d"))
rows_html = "".join(
    f'<tr><td>{name}</td><td class="numeric">{value}</td><td class="numeric">{error}</td></tr>'
    for name, value, error in metric_rows
)
metrics = (
    '<table aria-label="Predictions and typical reference errors">'
    '<thead><tr><th scope="col">Quantity</th><th scope="col" class="numeric">Prediction</th>'
    '<th scope="col" class="numeric">Reference error</th></tr></thead>'
    f'<tbody>{rows_html}</tbody></table>'
)
desktop_metrics.markdown(metrics, unsafe_allow_html=True)

csv_buffer = io.StringIO()
writer = csv.writer(csv_buffer)
writer.writerow(["phase", "time_days", "period_days", *bands,
                 "mass_solar", "logL", "teff_K", "X", "Y", "Z", "alpha", "ML",
                 *[f"{band}_mean_mag" for band in bands]])
for phase_value, magnitudes in zip(phase, curves.T):
    writer.writerow([phase_value, phase_value * period, period, *magnitudes,
                     mass, log_luminosity, temperature, round(hydrogen, 10), round(helium, 10),
                     metals, mixing_length, relation, *mean_magnitudes])
with result_column:
    st.container(key="mobile_metrics").markdown(metrics, unsafe_allow_html=True)
    downloads = st.container(horizontal=True)
    downloads.download_button("Download light-curve CSV", csv_buffer.getvalue(),
                                 file_name="cepheid_light_curves.csv", mime="text/csv", on_click="ignore")
    downloads.download_button("Download figure PNG", png, file_name="cepheid_light_curves.png",
                                 mime="image/png", on_click="ignore")

    st.caption("Reference errors are typical estimates from three-seed, 20-fold testing. "
               "Amplitude errors are relative to the reference peak-to-peak amplitude. "
               "The plotted ANRMSE summarizes all three light curves without phase alignment.")
    off_grid = (
        not np.isclose(log_luminosity, grid_luminosity, atol=.00005, rtol=0)
        or not np.isclose(helium, grid_helium, atol=.00005, rtol=0)
        or not any(np.isclose(metals, node, atol=1e-7, rtol=0) for node in metal_nodes)
        or not any(np.isclose(mixing_length, node, atol=1e-7, rtol=0) for node in mixing_nodes)
    )
    if off_grid:
        st.caption("Reference errors for this parameter combination are experimental.")
    st.caption("Mean magnitudes average the 400 phase samples. Amplitudes are peak to peak. "
               "Phase zero is set on the rising Gaia G branch at 15% of the amplitude above minimum brightness.")
