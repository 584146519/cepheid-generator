import csv
import hashlib
import io
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import streamlit as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

from cepheid_inference import (
    load_conservative_nmsd_model,
    load_error_model,
    load_model,
    predict,
    predict_conservative_nmsd,
    predict_errors,
)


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


CONFIDENCE_THRESHOLDS = (
    ("High", 0.0016),
    ("Moderate", 0.0625),
    ("Low", 1),
)


def confidence_level(nmsd):
    for label, upper in CONFIDENCE_THRESHOLDS:
        if nmsd < upper:
            return label
    return "Unreliable"


def confidence_guide():
    rows = ["| Confidence | Estimated NMSD |", "| --- | ---: |"]
    lower = None
    for label, upper in CONFIDENCE_THRESHOLDS:
        interval = f"< {upper:g}" if lower is None else f"{lower:g} ≤ NMSD < {upper:g}"
        rows.append(f"| {label} | {interval} |")
        lower = upper
    rows.append(f"| Unreliable | ≥ {lower:g} |")
    return "\n".join(rows)


def make_figure(phase, bands, curves, nmsd, confidence):
    figure = Figure(figsize=(7.3, 4.9), layout="constrained", facecolor="white")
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
    figure.suptitle(f"Conservative NMSD estimate: {nmsd:.3g}", x=.04, ha="left",
                    family="serif", fontsize=12)
    figure.text(.96, .984, f"Confidence: {confidence}", ha="right", va="top",
                family="serif", fontsize=11)
    png = io.BytesIO()
    figure.savefig(png, format="png", dpi=240, facecolor="white")
    return png.getvalue()


def read_batch_parameters(uploaded_file):
    """Read named input columns from a CSV or delimited text file."""
    text = uploaded_file.getvalue().decode("utf-8-sig")
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise ValueError("The uploaded file is empty.")

    sample = "\n".join(lines[:10])
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
        rows = list(csv.reader(lines, delimiter=delimiter))
    except csv.Error:
        rows = [line.split() for line in lines]

    aliases = {
        "m": "M", "mass": "M", "masssolar": "M",
        "msun": "M", "massmsun": "M",
        "l": "logL", "logl": "logL", "log10l": "logL", "logluminosity": "logL",
        "logllsun": "logL", "log10llsun": "logL",
        "t": "T", "teff": "T", "teffk": "T", "temperature": "T",
        "temperaturek": "T", "effectivetemperature": "T",
        "x": "X", "hydrogen": "X", "hydrogenmassfraction": "X", "xmfrac": "X",
        "z": "Z", "metallicity": "Z", "metalmassfraction": "Z", "zmfrac": "Z",
        "alpha": "alpha", "mixinglength": "alpha", "alphaml": "alpha",
        "ml": "ML", "case": "ML", "mlcase": "ML", "massluminosity": "ML",
        "massluminosityrelation": "ML", "relation": "ML",
        "name": "name", "model": "name", "id": "name",
    }

    def normalize_header(value):
        key = re.sub(r"[^a-z0-9]", "", value.lower())
        return aliases.get(key)

    headers = [normalize_header(value.strip()) for value in rows[0]]
    required = ("M", "logL", "T", "X", "Z", "alpha", "ML")
    if not all(name in headers for name in required):
        raise ValueError(
            "Add a header row with columns for M, logL, T, X, Z, alpha, and ML. "
            "An optional name column sets the output filenames."
        )

    positions = {name: headers.index(name) for name in required}
    name_position = headers.index("name") if "name" in headers else None
    models = []
    for row_number, row in enumerate(rows[1:], start=2):
        if not row or all(not value.strip() for value in row):
            continue
        try:
            values = [float(row[positions[name]]) for name in required[:-1]]
            relation = row[positions["ML"]].strip().upper()
            if relation in ("0", "0.0"):
                relation = "A"
            elif relation in ("1", "1.0"):
                relation = "B"
            if relation not in ("A", "B"):
                raise ValueError("ML must be A or B (or 0 or 1).")
            if not np.isfinite(values).all():
                raise ValueError("All seven parameter values must be finite.")
            name = row[name_position].strip() if name_position is not None else ""
            models.append({
                "name": name or f"model_{len(models) + 1:04d}",
                "parameters": [*values, int(relation == "B")],
            })
        except (IndexError, ValueError) as error:
            raise ValueError(f"Invalid data on row {row_number}: {error}") from error

    if not models:
        raise ValueError("The uploaded file has no model rows.")

    used_names = set()
    for model_row in models:
        base_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_row["name"]).strip("._")
        base_name = base_name or f"model_{len(used_names) + 1:04d}"
        name = base_name
        suffix = 2
        while name.lower() in used_names:
            name = f"{base_name}_{suffix}"
            suffix += 1
        model_row["name"] = name
        used_names.add(name.lower())
    return models


def make_model_csv(model, parameters, period, curves, errors, nmsd, confidence):
    """Create the sampled light-curve data and error estimates for one model."""
    phase = model["phase"]
    bands = model["bands"].tolist()
    amplitudes = np.ptp(curves, axis=-1)
    means = curves.mean(axis=-1)
    property_errors = {"period_error_days": errors["period_d"]}
    for index, band in enumerate(bands):
        code = ("G", "BP", "RP")[index]
        property_errors[f"{band}_amplitude_error_mag"] = (
            errors[f"amplitude_{code}_pct"] / 100 * amplitudes[index]
        )
        property_errors[f"{band}_mean_mag_error_mag"] = errors[f"mean_mag_{code}"]

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "phase", "time_days", "period_days", *bands,
        "mass_solar", "logL", "teff_K", "X", "Y", "Z", "alpha", "ML",
        *[f"{band}_mean_mag" for band in bands],
        *[f"{band}_amplitude_mag" for band in bands],
        *property_errors, "estimated_nmsd", "confidence",
    ])
    mass, log_luminosity, temperature, hydrogen, metals, alpha, relation = parameters
    helium = 1 - hydrogen - metals
    for phase_value, magnitudes in zip(phase, curves.T):
        writer.writerow([
            phase_value, phase_value * period, period, *magnitudes,
            mass, log_luminosity, temperature, round(hydrogen, 10), round(helium, 10), metals, alpha,
            "B" if relation else "A", *means, *amplitudes,
            *property_errors.values(), nmsd, confidence,
        ])
    return buffer.getvalue()


def make_batch_zip(models, interpolator, typical_error_model, conservative_model, progress):
    """Predict all uploaded models and package matching CSV and PNG files."""
    start = time.perf_counter()
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, model_row in enumerate(models, start=1):
            parameters = model_row["parameters"]
            period, curves = predict(interpolator, parameters)
            errors = predict_errors(typical_error_model, parameters)
            nmsd = predict_conservative_nmsd(conservative_model, parameters)
            confidence = confidence_level(nmsd)
            if not np.isfinite([period, nmsd, *errors.values()]).all() or not np.isfinite(curves).all():
                raise ValueError(f"Model {model_row['name']} produced a non-finite prediction. Check its parameters.")
            image = make_figure(
                interpolator["phase"],
                [r"Gaia $G$", r"Gaia $G_{\mathrm{BP}}$", r"Gaia $G_{\mathrm{RP}}$"],
                curves, nmsd, confidence,
            )
            data = make_model_csv(
                interpolator, parameters, period, curves, errors, nmsd, confidence
            )
            archive.writestr(f"data/{model_row['name']}.csv", data)
            archive.writestr(f"images/{model_row['name']}.png", image)
            elapsed = time.perf_counter() - start
            average = elapsed / index
            progress.progress(
                index / len(models),
                text=f"Generated {index} of {len(models)} models · "
                     f"average {average:.2f} s per model",
            )
    return result.getvalue(), (time.perf_counter() - start) / len(models)


st.set_page_config(page_title="Jerry’s Classical Cepheid Generator", layout="wide")
st.html("""
<style>
.stMainBlockContainer {
    padding-top: 3rem;
    max-width: 1700px;
    padding-inline: clamp(1rem, 4vw, 3.25rem);
}
.stMainBlockContainer h1 {
    font-size: clamp(1.6rem, 4vw, 2.25rem);
    line-height: 1.15;
}
.st-key-prediction_panel [data-testid="stImage"] img {
    width: 100%;
    height: auto;
}
.prediction-heading {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: .25rem 1rem;
}
.prediction-heading h3 { margin: 0; padding: 0; }
.prediction-confidence { font-size: .875rem; font-weight: 600; }
.st-key-prediction_table table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.875rem;
}
.st-key-prediction_table :is(th, td) {
    padding: 0.5rem 0.45rem;
    border-bottom: 1px solid var(--st-border-color, #d8dce2);
    text-align: left;
}
.st-key-prediction_table .numeric {
    text-align: right;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}
.st-key-generator_layout :has(> [data-testid="stColumn"] .st-key-parameter_panel) {
    display: grid;
    grid-template-columns: minmax(265px, 1fr) minmax(375px, 2fr) minmax(310px, 1.15fr);
    align-items: start;
    gap: 1rem;
}
.st-key-generator_layout :has(> [data-testid="stColumn"] .st-key-parameter_panel) > [data-testid="stColumn"] {
    width: 100%;
    min-width: 0;
}
@media (max-width: 1100px) {
    .st-key-generator_layout :has(> [data-testid="stColumn"] .st-key-parameter_panel) {
        grid-template-columns: minmax(0, 1fr);
    }
}
</style>
""")
st.title("Jerry’s Classical Cepheid Generator")

model = st.cache_resource(load_model)()
error_model = st.cache_resource(load_error_model)()
conservative_nmsd_model = st.cache_resource(load_conservative_nmsd_model)()
coverage = load_coverage()
metal_nodes = sorted(float(z) for z in coverage)
mixing_nodes = [1.5, 1.7]

with st.container(key="generator_layout"):
    parameter_column, curve_column, table_column = st.columns([1, 2, 1.15], gap="medium")

with parameter_column.container(key="parameter_panel", border=True):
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
nmsd = predict_conservative_nmsd(conservative_nmsd_model, parameters)
confidence = confidence_level(nmsd)
png = make_figure(phase, band_labels, curves, nmsd, confidence)

metric_rows = []
error_columns = {"period_error_days": errors["period_d"]}
for i, (band, code) in enumerate(zip(metric_labels, ("G", "BP", "RP"))):
    # At inference time the predicted amplitude supplies the magnitude scale.
    amplitude_error_mag = (errors[f"amplitude_{code}_pct"] / 100) * amplitudes[i]
    mean_error = errors[f"mean_mag_{code}"]
    error_columns[f"{bands[i]}_amplitude_error_mag"] = amplitude_error_mag
    error_columns[f"{bands[i]}_mean_mag_error_mag"] = mean_error
    metric_rows.append((f"{band} amplitude", f"{amplitudes[i]:.4f} mag",
                        f"{amplitude_error_mag:.4f} mag"))
    metric_rows.append((f"{band} mean magnitude", f"{mean_magnitudes[i]:.4f} mag",
                        f"{mean_error:.4f} mag"))
metric_rows.append(("Pulsation period", f"{period:.5f} d", f"{errors['period_d']:.4f} d"))
rows_html = "".join(
    f'<tr><td>{name}</td><td class="numeric">{value}</td><td class="numeric">{error}</td></tr>'
    for name, value, error in metric_rows
)
metrics = (
    '<table aria-label="Predictions and typical reference errors">'
    '<thead><tr><th scope="col">Quantity</th><th scope="col" class="numeric">Prediction</th>'
    '<th scope="col" class="numeric">Typical error</th></tr></thead>'
    f'<tbody>{rows_html}</tbody></table>'
)

csv_data = make_model_csv(model, parameters, period, curves, errors, nmsd, confidence)
with curve_column.container(key="prediction_panel", border=True):
    st.html('<div class="prediction-heading"><h3>Predicted light curves</h3>'
            f'<span class="prediction-confidence">Confidence: {confidence}</span></div>')
    st.image(png, width="stretch",
             alt="Predicted Gaia G, BP, and RP magnitudes versus pulsation phase.")
    downloads = st.container(horizontal=True)
    downloads.download_button("Download CSV", csv_data,
                              file_name="cepheid_light_curves.csv", mime="text/csv", on_click="ignore")
    downloads.download_button("Download PNG", png, file_name="cepheid_light_curves.png",
                              mime="image/png", on_click="ignore")
    with st.expander("Confidence thresholds"):
        st.markdown(confidence_guide())

with table_column.container(key="properties_panel", border=True):
    st.subheader("Predicted properties")
    st.container(key="prediction_table").html(metrics)
    st.caption("Amplitude errors in mag use the predicted peak-to-peak amplitude for conversion. "
               "NMSD includes the three light curves and the period.")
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

st.caption("Contact Jerry · [jerr@mail.bnu.edu.cn](mailto:jerr@mail.bnu.edu.cn)")

with st.expander("Batch generation from CSV or TXT"):
    st.caption(
        "Upload a table with a header row for M, logL, T, X, Z, alpha, and ML. "
        "Use A or B for ML. An optional name column controls each model's output filenames."
    )
    st.code(
        "M,logL,T,X,Z,alpha,ML,name\n"
        "7.4,4.01,4450,0.746,0.004,1.5,B,model_1",
        language="text",
    )
    uploaded_batch = st.file_uploader(
        "Parameter table", type=("csv", "txt"), key="batch_parameter_file"
    )
    if uploaded_batch is not None:
        file_bytes = uploaded_batch.getvalue()
        batch_signature = hashlib.sha256(file_bytes).hexdigest()
        try:
            batch_models = read_batch_parameters(uploaded_batch)
            st.caption(f"{len(batch_models)} models ready.")
        except ValueError as error:
            batch_models = None
            st.error(str(error))

        if batch_models is not None and st.button("Generate batch files", key="generate_batch"):
            st.session_state.pop("batch_result", None)
            progress = st.progress(0, text="Starting batch generation")
            try:
                archive, average_seconds = make_batch_zip(
                    batch_models, model, error_model, conservative_nmsd_model, progress
                )
                st.session_state["batch_result"] = (
                    batch_signature, archive, len(batch_models), average_seconds
                )
            except Exception as error:
                st.error(f"Batch generation failed: {error}")

        batch_result = st.session_state.get("batch_result")
        if batch_result is not None and batch_result[0] == batch_signature:
            _, archive, model_count, average_seconds = batch_result
            st.success(
                f"Generated {model_count} models. Average time: "
                f"{average_seconds:.2f} seconds per model."
            )
            st.download_button(
                "Download CSV and image folders",
                archive,
                file_name="cepheid_batch_results.zip",
                mime="application/zip",
                key="download_batch_results",
                on_click="ignore",
            )
