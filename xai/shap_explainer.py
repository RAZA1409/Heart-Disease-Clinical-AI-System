"""
Core Explainable AI (SHAP) utilities, caching, validation, and visualization rendering.
Supports Logistic Regression (LinearExplainer), Random Forest (TreeExplainer),
and RBF SVM (KernelExplainer) across the Multi-Disease Clinical AI System.
"""

from collections import OrderedDict
import hashlib
import io
import json
import math
import os
import threading
import numpy as np

from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure


XAI_CLINICAL_DISCLAIMER = (
    "These explanations describe how the machine learning model arrived at its prediction. "
    "They do not establish medical causation and should not replace professional clinical assessment."
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SHAP_REFERENCE_FILENAME = "shap_reference.pkl"

CACHE_MAX_SIZE = 256
_CACHE_LOCK = threading.RLock()
_EXPLANATION_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_PLOT_LOCK = threading.Lock()


class XAIError(Exception):
    """Base exception for controlled Explainable AI failures."""


class XAIValidationError(XAIError):
    """Raised when patient feature inputs or identifiers fail validation."""


class XAIModelUnavailableError(XAIError):
    """Raised when required model or explainer artifacts cannot be loaded."""


def parse_finite_float(value, field_name):
    """Validate and coerce an input clinical value to a finite float."""
    if value is None:
        raise XAIValidationError(f"Missing clinical feature value for '{field_name}'.")
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise XAIValidationError(f"Blank clinical feature value for '{field_name}'.")
        value = cleaned
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise XAIValidationError(
            f"Invalid non-numeric clinical value for '{field_name}'."
        ) from exc
    if not math.isfinite(num):
        raise XAIValidationError(f"Non-finite clinical value for '{field_name}'.")
    return num


def format_numeric_value(value, decimals=None):
    """Format clinical numbers cleanly without trailing noise."""
    if value is None:
        return "N/A"
    num = float(value)
    if decimals is not None:
        return f"{num:.{decimals}f}"
    if num.is_integer():
        return str(int(num))
    if abs(num) < 1.0:
        return f"{num:.4f}".rstrip("0").rstrip(".") or "0"
    return f"{num:.2f}".rstrip("0").rstrip(".") or "0"


def resolve_positive_class_index(classes, positive_label=1):
    """Locate the index of the positive disease class on an estimator."""
    if classes is None:
        raise XAIModelUnavailableError("Estimator does not expose class labels.")
    class_list = list(classes)
    if positive_label not in class_list:
        raise XAIModelUnavailableError(
            f"Positive class label {positive_label!r} not found in estimator classes {class_list!r}."
        )
    return class_list.index(positive_label)


def compute_model_version(artifact_paths):
    """Compute a compact version fingerprint from model artifact metadata."""
    hasher = hashlib.sha256()
    for path in sorted(str(p) for p in artifact_paths if p):
        abs_path = os.path.abspath(path)
        name = os.path.basename(abs_path)
        if os.path.exists(abs_path):
            stat = os.stat(abs_path)
            hasher.update(f"{name}:{stat.st_size}:{stat.st_mtime_ns};".encode("utf-8"))
        else:
            hasher.update(f"{name}:missing;".encode("utf-8"))
    return hasher.hexdigest()[:16]


def compute_feature_fingerprint(ordered_pairs):
    """Compute a deterministic hash over ordered (feature_name, float_value) pairs."""
    canonical = [[str(name), round(float(val), 8)] for name, val in ordered_pairs]
    encoded = json.dumps(canonical, separators=(",", ":"), sort_keys=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def get_cached_explanation(disease_type, patient_id, model_version, feature_fingerprint):
    """Fetch a deep-safe copy of a cached SHAP explanation matching exact identity & inputs."""
    if not patient_id or not model_version or not feature_fingerprint:
        return None
    key = (str(disease_type), str(patient_id), str(model_version), str(feature_fingerprint))
    with _CACHE_LOCK:
        entry = _EXPLANATION_CACHE.get(key)
        if entry is None:
            return None
        _EXPLANATION_CACHE.move_to_end(key)
        copied = _clone_payload(entry)
        copied["cache_hit"] = True
        return copied


def store_cached_explanation(
    disease_type,
    patient_id,
    model_version,
    feature_fingerprint,
    payload,
    max_size=CACHE_MAX_SIZE,
):
    """Store an explanation in bounded LRU memory, evicting oldest entries when needed."""
    if not patient_id or not model_version or not feature_fingerprint:
        return
    key = (str(disease_type), str(patient_id), str(model_version), str(feature_fingerprint))
    stored = _clone_payload(payload)
    stored["cache_hit"] = False
    with _CACHE_LOCK:
        _EXPLANATION_CACHE[key] = stored
        _EXPLANATION_CACHE.move_to_end(key)
        while len(_EXPLANATION_CACHE) > max(1, int(max_size)):
            _EXPLANATION_CACHE.popitem(last=False)


def clear_xai_cache(disease_type=None, patient_id=None):
    """Clear all cached SHAP explanations or filter by disease_type / patient_id."""
    with _CACHE_LOCK:
        if disease_type is None and patient_id is None:
            _EXPLANATION_CACHE.clear()
            return
        to_delete = [
            key
            for key in _EXPLANATION_CACHE
            if (disease_type is None or key[0] == str(disease_type))
            and (patient_id is None or key[1] == str(patient_id))
        ]
        for key in to_delete:
            del _EXPLANATION_CACHE[key]


def get_xai_cache_stats():
    """Return current cache occupancy without exposing clinical values."""
    with _CACHE_LOCK:
        return {
            "size": len(_EXPLANATION_CACHE),
            "max_size": CACHE_MAX_SIZE,
            "keys": [(k[0], k[1], k[2]) for k in _EXPLANATION_CACHE.keys()],
        }


def _clone_payload(payload):
    """Return an isolated JSON-safe copy so callers cannot mutate cached entries."""
    return json.loads(json.dumps(payload))


def extract_positive_class_shap(raw_shap, expected_value, pos_idx, expected_n_features):
    """Normalize SHAP output across binary/multiclass array and list return shapes."""
    if isinstance(raw_shap, list):
        if pos_idx >= len(raw_shap):
            raise XAIError(
                f"SHAP output list length {len(raw_shap)} missing positive index {pos_idx}."
            )
        sv = np.asarray(raw_shap[pos_idx], dtype=float)
        if sv.ndim == 2:
            sv = sv[0]
        else:
            sv = sv.reshape(-1)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            if pos_idx >= arr.shape[2]:
                raise XAIError(
                    f"3D SHAP array class dimension {arr.shape[2]} missing index {pos_idx}."
                )
            sv = arr[0, :, pos_idx]
        elif arr.ndim == 2:
            # Handle single-sample (1, F) vs multi-class unnested edge cases carefully
            if arr.shape[0] == 1 and arr.shape[1] == expected_n_features:
                sv = arr[0]
            elif arr.shape[1] == 2 and arr.shape[0] == expected_n_features:
                sv = arr[:, pos_idx]
            else:
                raise XAIError(
                    f"Unexpected 2D SHAP shape {arr.shape}; expected ({1}, {expected_n_features})."
                )
        elif arr.ndim == 1:
            sv = arr
        else:
            raise XAIError(f"Unsupported SHAP output dimensionality: {arr.ndim}D.")

    if sv.shape != (expected_n_features,):
        raise XAIError(
            f"SHAP feature dimension mismatch: got {sv.shape}, expected ({expected_n_features},)."
        )
    if not np.all(np.isfinite(sv)):
        raise XAIError("SHAP explanation produced non-finite values.")

    ev_arr = np.asarray(expected_value, dtype=float).reshape(-1)
    if ev_arr.size == 1:
        base_val = float(ev_arr[0])
    elif pos_idx < ev_arr.size:
        base_val = float(ev_arr[pos_idx])
    else:
        raise XAIError(
            f"SHAP expected_value size {ev_arr.size} incompatible with positive class index {pos_idx}."
        )

    if not math.isfinite(base_val):
        raise XAIError("SHAP expected baseline value is not finite.")

    return sv, base_val


def build_explanation_payload(
    *,
    disease_type,
    disease_label,
    patient_id,
    patient_name=None,
    explainer_name,
    model_name,
    model_version,
    feature_fingerprint,
    positive_class_label,
    output_unit,
    base_value,
    model_output,
    predicted_probability_pct,
    predicted_label,
    risk_level,
    feature_items,
    preprocessing_note="",
    top_k=5,
    waterfall_k=10,
):
    """Build the standardized local SHAP explanation payload for UI, JSON API, and PDFs."""
    enriched = []
    total_abs = sum(abs(float(item["shap_value"])) for item in feature_items)

    for item in feature_items:
        phi = float(item["shap_value"])
        abs_phi = abs(phi)
        if phi > 1e-6:
            direction = "increases"
            direction_label = f"Increased {positive_class_label} Risk"
        elif phi < -1e-6:
            direction = "decreases"
            direction_label = f"Decreased {positive_class_label} Risk"
        else:
            direction = "neutral"
            direction_label = "Minimal Net Impact"

        enriched.append(
            {
                "name": str(item["name"]),
                "display_name": str(item["display_name"]),
                "raw_value": float(item["raw_value"]),
                "formatted_value": str(item["formatted_value"]),
                "value_note": str(item.get("value_note") or ""),
                "unit": str(item.get("unit") or ""),
                "shap_value": round(phi, 6),
                "abs_shap": round(abs_phi, 6),
                "direction": direction,
                "direction_label": direction_label,
                "impact_pct_share": round((abs_phi / total_abs) * 100.0, 1)
                if total_abs > 1e-12
                else 0.0,
            }
        )

    enriched.sort(key=lambda x: (-x["abs_shap"], x["display_name"]))
    for rank, row in enumerate(enriched, start=1):
        row["rank"] = rank

    top_features = enriched[: max(1, min(top_k, len(enriched)))]
    positive_contributors = [r for r in enriched if r["direction"] == "increases"]
    negative_contributors = [r for r in enriched if r["direction"] == "decreases"]

    # Build cumulative Waterfall progression: start from base_value -> top features -> remaining net
    displayed = enriched[: min(waterfall_k, len(enriched))]
    remaining = enriched[min(waterfall_k, len(enriched)) :]
    running = float(base_value)
    waterfall_steps = []
    for row in displayed:
        phi = float(row["shap_value"])
        start = running
        end = running + phi
        waterfall_steps.append(
            {
                "label": row["display_name"],
                "display_name": row["display_name"],
                "formatted_value": row["formatted_value"],
                "shap_value": round(phi, 6),
                "start": round(start, 6),
                "end": round(end, 6),
                "direction": row["direction"],
                "is_other": False,
            }
        )
        running = end

    if remaining:
        other_sum = sum(float(r["shap_value"]) for r in remaining)
        start = running
        end = running + other_sum
        waterfall_steps.append(
            {
                "label": f"{len(remaining)} Other Features (Net)",
                "display_name": f"{len(remaining)} Other Features (Net)",
                "formatted_value": f"{len(remaining)} parameters",
                "shap_value": round(other_sum, 6),
                "start": round(start, 6),
                "end": round(end, 6),
                "direction": "increases" if other_sum > 1e-6 else ("decreases" if other_sum < -1e-6 else "neutral"),
                "is_other": True,
            }
        )
        running = end

    additivity_error = abs(float(model_output) - (float(base_value) + sum(float(i["shap_value"]) for i in feature_items)))
    narrative = _compose_clinical_narrative(
        positive_class_label=positive_class_label,
        predicted_probability_pct=predicted_probability_pct,
        positive_contributors=positive_contributors,
        negative_contributors=negative_contributors,
    )

    unit_label = "Log-Odds (Logit)" if output_unit == "log_odds" else "Probability Score (0–1)"

    return {
        "available": True,
        "disease_type": disease_type,
        "disease_label": disease_label,
        "patient_id": str(patient_id or ""),
        "patient_name": str(patient_name or ""),
        "explainer_name": explainer_name,
        "model_name": model_name,
        "model_version": model_version,
        "feature_fingerprint": feature_fingerprint,
        "positive_class_label": positive_class_label,
        "output_unit": output_unit,
        "output_unit_label": unit_label,
        "base_value": round(float(base_value), 6),
        "model_output": round(float(model_output), 6),
        "additivity_error": round(additivity_error, 8),
        "predicted_probability": round(float(predicted_probability_pct), 2),
        "predicted_label": str(predicted_label),
        "risk_level": str(risk_level),
        "feature_count": len(enriched),
        "contributions": enriched,
        "top_features": top_features,
        "positive_contributors": positive_contributors,
        "negative_contributors": negative_contributors,
        "waterfall": {
            "base_value": round(float(base_value), 6),
            "model_output": round(float(model_output), 6),
            "output_unit": output_unit,
            "output_unit_label": unit_label,
            "steps": waterfall_steps,
        },
        "preprocessing_note": preprocessing_note,
        "narrative_summary": narrative,
        "clinical_disclaimer": XAI_CLINICAL_DISCLAIMER,
        "cache_hit": False,
    }


def _compose_clinical_narrative(
    *,
    positive_class_label,
    predicted_probability_pct,
    positive_contributors,
    negative_contributors,
):
    """Build factual non-causal prose summarizing top contributing features."""
    parts = [
        f"For this patient profile, the model outputs a {float(predicted_probability_pct):.1f}% "
        f"statistical probability for '{positive_class_label}'."
    ]
    if positive_contributors:
        pos_names = ", ".join(
            f"{item['display_name']} ({item['formatted_value']}, +{item['shap_value']:.3f})"
            for item in positive_contributors[:3]
        )
        parts.append(f"Factors pushing model output higher include: {pos_names}.")
    if negative_contributors:
        neg_names = ", ".join(
            f"{item['display_name']} ({item['formatted_value']}, {item['shap_value']:.3f})"
            for item in negative_contributors[:3]
        )
        parts.append(f"Factors offsetting or lowering model output include: {neg_names}.")
    return " ".join(parts)


def render_waterfall_png(explanation):
    """Render a crisp SHAP waterfall chart PNG using Matplotlib Agg without global plt state."""
    waterfall = explanation["waterfall"]
    steps = list(waterfall["steps"])
    base_val = float(waterfall["base_value"])
    final_val = float(waterfall["model_output"])
    unit_label = explanation.get("output_unit_label", "Model Output")

    if not steps:
        raise XAIError("Cannot render SHAP waterfall without contribution steps.")

    # Show top-most driver at the top of the horizontal plot, ending cleanly at E[f(x)] -> f(x)
    ordered = list(reversed(steps))
    y_positions = np.arange(len(ordered))

    labels = []
    for step in ordered:
        if step.get("is_other"):
            labels.append(step["display_name"])
        else:
            labels.append(f"{step['display_name']} = {step['formatted_value']}")

    fig_height = max(3.6, 0.48 * len(ordered) + 1.55)
    with _PLOT_LOCK:
        fig = Figure(figsize=(8.6, fig_height), dpi=150, facecolor="#F8FAFD")
        FigureCanvas(fig)
        ax = fig.add_subplot(111)
        ax.set_facecolor("#FFFFFF")

        all_x = [base_val, final_val]
        for step in ordered:
            all_x.extend([float(step["start"]), float(step["end"])])
        x_min, x_max = min(all_x), max(all_x)
        span = max(x_max - x_min, 0.05)
        pad_left = span * 0.20
        pad_right = span * 0.24

        for idx, step in enumerate(ordered):
            start = float(step["start"])
            end = float(step["end"])
            phi = float(step["shap_value"])
            width = end - start
            color = "#DC2626" if phi >= 0 else "#16A34A"
            edge = "#991B1B" if phi >= 0 else "#166534"
            if abs(width) < span * 0.004:
                width = (span * 0.004) if phi >= 0 else -(span * 0.004)
            ax.barh(
                idx,
                width,
                left=start,
                height=0.58,
                color=color,
                edgecolor=edge,
                linewidth=0.6,
                alpha=0.90,
                zorder=3,
            )
            # Guide line connecting sequential cumulative positions cleanly
            if idx > 0:
                ax.plot(
                    [start, start],
                    [idx - 0.55, idx + 0.3],
                    color="#CBD5E1",
                    linestyle=":",
                    linewidth=0.9,
                    zorder=2,
                )

            sign_str = f"+{phi:.3f}" if phi >= 0 else f"{phi:.3f}"
            text_bbox = dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.85)
            if phi >= 0:
                ax.text(
                    max(start, end) + span * 0.02,
                    idx,
                    sign_str,
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#B91C1C",
                    bbox=text_bbox,
                    zorder=5,
                )
            else:
                ax.text(
                    min(start, end) - span * 0.02,
                    idx,
                    sign_str,
                    va="center",
                    ha="right",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#166534",
                    bbox=text_bbox,
                    zorder=5,
                )

        ax.axvline(base_val, color="#5F6F89", linestyle="--", linewidth=1.2, zorder=2)
        ax.axvline(final_val, color="#4D6F96", linestyle="-", linewidth=1.3, alpha=0.8, zorder=2)

        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels, fontsize=8.8, color="#1F293D")
        ax.set_xlim(x_min - pad_left, x_max + pad_right)
        ax.set_ylim(-0.75, len(ordered) - 0.1)
        ax.grid(axis="x", color="#E3EBF5", linestyle="-", linewidth=0.8, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#D5DFEB")
        ax.spines["bottom"].set_color("#D5DFEB")
        ax.tick_params(axis="x", colors="#43526B", labelsize=8.5)

        ax.set_xlabel(
            f"{unit_label}   (Baseline E[f(x)] = {base_val:.3f}  →  Model Output f(x) = {final_val:.3f})",
            fontsize=9,
            color="#43526B",
            labelpad=8,
        )
        ax.set_title(
            f"SHAP Waterfall Explanation — {explanation['disease_label']} ({explanation['explainer_name']})",
            fontsize=10.5,
            fontweight="bold",
            color="#1F293D",
            pad=12,
            loc="left",
        )

        # Annotate vertical lines cleanly in axes coordinates near bottom/top margins
        ax.text(
            base_val,
            -0.66,
            f" E[f(x)]={base_val:.3f}",
            fontsize=8,
            color="#5F6F89",
            va="center",
            ha="left",
        )
        ax.text(
            final_val,
            len(ordered) - 0.25,
            f" f(x)={final_val:.3f}",
            fontsize=8.3,
            fontweight="bold",
            color="#4D6F96",
            va="center",
            ha="left",
        )

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#F8FAFD")
        buf.seek(0)
        return buf.getvalue()


def render_global_summary_png(global_summary):
    """Render a clean dual-panel Global SHAP Summary (Mean |SHAP| + Impact Swarm) PNG."""
    features = list(global_summary.get("features") or [])
    swarm_points = global_summary.get("beeswarm") or []
    if not features:
        raise XAIError("Global SHAP summary data is unavailable.")

    top_feats = list(reversed(features[: min(12, len(features))]))
    names = [f["display_name"] for f in top_feats]
    means = [float(f["mean_abs_shap"]) for f in top_feats]
    y_pos = np.arange(len(top_feats))
    feat_index = {f["name"]: idx for idx, f in enumerate(top_feats)}

    with _PLOT_LOCK:
        has_swarm = bool(swarm_points)
        ncols = 2 if has_swarm else 1
        fig_w = 11.2 if has_swarm else 7.2
        fig_h = max(4.0, 0.42 * len(top_feats) + 1.4)
        fig = Figure(figsize=(fig_w, fig_h), dpi=150, facecolor="#F8FAFD")
        FigureCanvas(fig)

        ax1 = fig.add_subplot(1, ncols, 1)
        ax1.set_facecolor("#FFFFFF")
        ax1.barh(y_pos, means, height=0.60, color="#5B7FA6", edgecolor="#4D6F96", linewidth=0.5, zorder=3)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(names, fontsize=8.8, color="#1F293D")
        ax1.grid(axis="x", color="#E3EBF5", zorder=1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.spines["left"].set_color("#D5DFEB")
        ax1.spines["bottom"].set_color("#D5DFEB")
        ax1.tick_params(axis="x", colors="#43526B", labelsize=8.5)
        ax1.set_xlabel(
            f"Mean |SHAP Value| ({global_summary.get('output_unit_label', 'Model Output')})",
            fontsize=8.8,
            color="#43526B",
        )
        ax1.set_title("Global Mean |SHAP| Importance", fontsize=10, fontweight="bold", color="#1F293D", loc="left")

        if has_swarm:
            ax2 = fig.add_subplot(1, 2, 2, sharey=ax1)
            ax2.set_facecolor("#FFFFFF")
            xs, ys, cs = [], [], []
            rng = np.random.default_rng(42)
            for row in swarm_points:
                fname = row.get("name")
                if fname not in feat_index:
                    continue
                idx = feat_index[fname]
                xs.append(float(row["shap_value"]))
                ys.append(idx + float(rng.uniform(-0.18, 0.18)))
                cs.append(float(row.get("norm_value", 0.5)))

            sc = ax2.scatter(
                xs,
                ys,
                c=cs,
                cmap="coolwarm",
                vmin=0.0,
                vmax=1.0,
                s=18,
                alpha=0.82,
                edgecolors="none",
                zorder=3,
            )
            ax2.axvline(0.0, color="#5F6F89", linestyle="--", linewidth=1.1, zorder=2)
            ax2.grid(axis="x", color="#E3EBF5", zorder=1)
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.spines["left"].set_color("#D5DFEB")
            ax2.spines["bottom"].set_color("#D5DFEB")
            ax2.tick_params(axis="y", labelleft=False)
            ax2.tick_params(axis="x", colors="#43526B", labelsize=8.5)
            ax2.set_xlabel("SHAP Contribution on Training Cohort", fontsize=8.8, color="#43526B")
            ax2.set_title("Cohort Feature Impact Distribution", fontsize=10, fontweight="bold", color="#1F293D", loc="left")
            cbar = fig.colorbar(sc, ax=ax2, fraction=0.045, pad=0.03)
            cbar.set_ticks([0.05, 0.95])
            cbar.set_ticklabels(["Low", "High"])
            cbar.ax.tick_params(labelsize=8, colors="#43526B")
            cbar.set_label("Feature Value", fontsize=8.5, color="#43526B")

        fig.suptitle(
            f"{global_summary.get('disease_label', 'Clinical Model')} — Global SHAP Explainability ({global_summary.get('explainer_name', '')})",
            fontsize=11,
            fontweight="bold",
            color="#1F293D",
            y=1.01,
        )
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#F8FAFD")
        buf.seek(0)
        return buf.getvalue()
