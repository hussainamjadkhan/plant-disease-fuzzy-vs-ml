# app.py
"""
Plant Disease Diagnosis — Fuzzy Logic vs ML
Streamlit dashboard with 3 tabs:
  1. Eucalyptus Diagnosis (interactive fuzzy expert system)
  2. ML vs Fuzzy Comparison (metrics, charts, SHAP, per-class)
  3. How It Works (system architecture explanation)
"""

import streamlit as st
import os
import json

from fuzzy.controller import diagnose
from fuzzy.rules import DISEASE_LABELS
from utils.mapping import (
    map_leaf_spot,
    map_leaf_coverage,
    map_humidity,
    map_location,
    map_mycelium,
    map_canker,
    map_terminal_shoot,
)


# ---- Page Config ----
st.set_page_config(
    page_title="Plant Disease Diagnosis - Fuzzy Logic vs ML",
    page_icon="🌿",
    layout="wide",
)

# ---- Custom CSS ----
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Header gradient */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #e0e0e0;
        font-weight: 700;
        font-size: 1.8rem;
        margin: 0;
    }
    .main-header p {
        color: #8892b0;
        font-size: 0.95rem;
        margin: 0.3rem 0 0 0;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.25);
    }
    .metric-card .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0.3rem 0;
    }
    .metric-card .metric-label {
        font-size: 0.85rem;
        color: #8892b0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-card .metric-sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.2rem;
    }
    .metric-green .metric-value { color: #4ade80; }
    .metric-orange .metric-value { color: #fb923c; }
    .metric-purple .metric-value { color: #a78bfa; }
    .metric-blue .metric-value { color: #60a5fa; }
    .metric-rose .metric-value { color: #fb7185; }

    /* Diagnosis result hero */
    .diagnosis-hero {
        background: linear-gradient(135deg, #064e3b, #065f46);
        border: 1px solid rgba(52, 211, 153, 0.3);
        border-radius: 14px;
        padding: 1.8rem 2rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
    }
    .diagnosis-hero.no-disease {
        background: linear-gradient(135deg, #1e3a5f, #1e293b);
        border: 1px solid rgba(96, 165, 250, 0.3);
    }
    .diagnosis-hero h2 {
        color: #ecfdf5;
        font-size: 1.5rem;
        font-weight: 600;
        margin: 0;
    }
    .diagnosis-hero .conf-badge {
        display: inline-block;
        background: rgba(52, 211, 153, 0.2);
        color: #6ee7b7;
        border-radius: 50px;
        padding: 0.3rem 1rem;
        font-size: 0.9rem;
        font-weight: 600;
        margin-top: 0.6rem;
    }

    /* Rule cards */
    .rule-card {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255,255,255,0.06);
        border-left: 3px solid #6366f1;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.88rem;
    }
    .rule-card .rule-strength {
        color: #a78bfa;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .rule-card .rule-desc {
        color: #cbd5e1;
    }
    .rule-card .rule-disease {
        color: #64748b;
        font-size: 0.8rem;
        font-style: italic;
    }

    /* Comparison table styling */
    .comp-table {
        width: 100%;
        border-collapse: collapse;
        margin: 1rem 0;
        font-size: 0.9rem;
    }
    .comp-table th {
        background: rgba(30, 41, 59, 0.8);
        color: #94a3b8;
        padding: 0.8rem 1rem;
        text-align: left;
        font-weight: 600;
        text-transform: uppercase;
        font-size: 0.75rem;
        letter-spacing: 0.5px;
        border-bottom: 2px solid rgba(255,255,255,0.08);
    }
    .comp-table td {
        padding: 0.7rem 1rem;
        border-bottom: 1px solid rgba(255,255,255,0.04);
        color: #e2e8f0;
    }
    .comp-table tr:hover td {
        background: rgba(255,255,255,0.02);
    }
    .comp-table .winner { color: #4ade80; font-weight: 600; }

    /* Preset buttons */
    .preset-label {
        color: #94a3b8;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }

    /* Section dividers */
    .section-divider {
        border: none;
        height: 1px;
        background: linear-gradient(to right, transparent, rgba(255,255,255,0.1), transparent);
        margin: 2rem 0;
    }

    /* Insight box */
    .insight-box {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border: 1px solid rgba(129, 140, 248, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .insight-box h4 {
        color: #a5b4fc;
        margin: 0 0 0.5rem 0;
        font-size: 0.95rem;
    }
    .insight-box p {
        color: #c7d2fe;
        margin: 0;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    /* How-it-works step cards */
    .step-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        height: 100%;
    }
    .step-card .step-num {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        width: 28px;
        height: 28px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.85rem;
        margin-bottom: 0.6rem;
    }
    .step-card h4 {
        color: #e2e8f0;
        margin: 0.3rem 0;
        font-size: 1rem;
    }
    .step-card p {
        color: #94a3b8;
        font-size: 0.85rem;
        line-height: 1.5;
        margin: 0;
    }

    /* Hide default Streamlit elements for cleaner look */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ================================================================== #
#  Presets for quick demo
# ================================================================== #
PRESETS = {
    "-- Select a preset --": {},
    "Pink Disease (Classic)": {
        "leaf_spot": "none", "leaf_coverage": "none",
        "humidity": "high_humidity", "location": "stem_branch_surface",
        "mycelium": "pink_pustules", "canker": "elongated_diffuse",
        "terminal_shoot": "blighted",
    },
    "Cylindrocladium Blight": {
        "leaf_spot": "choc_grey_irregular", "leaf_coverage": "much_of_leaf",
        "humidity": "frequent_rain", "location": "unknown",
        "mycelium": "none", "canker": "none",
        "terminal_shoot": "healthy",
    },
    "Aulographina Leaf Spot": {
        "leaf_spot": "dark_corky", "leaf_coverage": "partial",
        "humidity": "low_dry", "location": "unknown",
        "mycelium": "none", "canker": "none",
        "terminal_shoot": "healthy",
    },
    "Healthy Tree": {
        "leaf_spot": "none", "leaf_coverage": "none",
        "humidity": "low_dry", "location": "unknown",
        "mycelium": "none", "canker": "none",
        "terminal_shoot": "healthy",
    },
}


# ================================================================== #
#  Tabs
# ================================================================== #
tab1, tab2, tab3 = st.tabs([
    "🌿 Eucalyptus Diagnosis",
    "📊 ML vs Fuzzy Comparison",
    "🔬 How It Works",
])


# ================================================================== #
#  TAB 1: Eucalyptus Fuzzy Diagnosis
# ================================================================== #
with tab1:
    st.markdown("""
    <div class="main-header">
        <h1>🌿 Eucalyptus Disease Diagnosis</h1>
        <p>Fuzzy Logic Expert System — 25 rules, 17 input variables, 10 disease classes</p>
    </div>
    """, unsafe_allow_html=True)

    # Preset selector
    preset_name = st.selectbox(
        "Quick Demo Presets",
        list(PRESETS.keys()),
        index=0,
        help="Select a preset to auto-fill symptoms for a known disease. Click Diagnose to see the result.",
    )
    preset = PRESETS[preset_name]

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("##### 🍃 Leaf Symptoms")
        leaf_spot_label = st.selectbox(
            "Leaf Spot Appearance",
            ["none", "choc_grey_irregular", "grey_water_soaked", "dark_corky",
             "med_large_reddish_brown", "large_brown_purple_margin",
             "vary_shape_color_both_sides"],
            index=["none", "choc_grey_irregular", "grey_water_soaked", "dark_corky",
                   "med_large_reddish_brown", "large_brown_purple_margin",
                   "vary_shape_color_both_sides"].index(
                       preset.get("leaf_spot", "none")),
            help="Choose the description that best matches the leaf spots observed.",
        )
        leaf_coverage_label = st.selectbox(
            "Leaf Coverage by Lesions",
            ["none", "margin_only", "partial", "much_of_leaf", "entire_leaf"],
            index=["none", "margin_only", "partial", "much_of_leaf", "entire_leaf"].index(
                preset.get("leaf_coverage", "none")),
            help="How much of the leaf area is affected?",
        )

    with col2:
        st.markdown("##### 🌤 Environment & Location")
        humidity_label = st.selectbox(
            "Humidity / Rainfall",
            ["low_dry", "high_humidity", "frequent_rain"],
            index=["low_dry", "high_humidity", "frequent_rain"].index(
                preset.get("humidity", "low_dry")),
        )
        location_label = st.selectbox(
            "Location of Symptoms",
            ["lower_crowns", "coppice_shoots", "young_leaves", "young_tops",
             "stem_branch_surface", "underside_dead_branches", "unknown"],
            index=["lower_crowns", "coppice_shoots", "young_leaves", "young_tops",
                   "stem_branch_surface", "underside_dead_branches", "unknown"].index(
                       preset.get("location", "unknown")),
            help="Where on the tree are symptoms most visible?",
        )

    with col3:
        st.markdown("##### 🪵 Stem & Shoot")
        mycelium_label = st.selectbox(
            "Mycelium Appearance",
            ["none", "cobweb_white", "pink_pustules", "salmon_crust", "orange_red"],
            index=["none", "cobweb_white", "pink_pustules", "salmon_crust", "orange_red"].index(
                preset.get("mycelium", "none")),
        )
        canker_label = st.selectbox(
            "Canker Type",
            ["none", "elongated_diffuse", "discrete_sunken", "large_necrotic", "basal"],
            index=["none", "elongated_diffuse", "discrete_sunken", "large_necrotic", "basal"].index(
                preset.get("canker", "none")),
        )
        terminal_shoot_label = st.selectbox(
            "Terminal Shoot Condition",
            ["totally_defoliated", "blighted", "healthy"],
            index=["totally_defoliated", "blighted", "healthy"].index(
                preset.get("terminal_shoot", "healthy")),
        )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    center_col = st.columns([1, 2, 1])[1]
    with center_col:
        run_button = st.button("🔍 Run Diagnosis", use_container_width=True, type="primary")

    if run_button:
        inputs = {
            "leaf_spot": map_leaf_spot(leaf_spot_label),
            "leaf_coverage": map_leaf_coverage(leaf_coverage_label),
            "humidity": map_humidity(humidity_label),
            "location": map_location(location_label),
            "mycelium": map_mycelium(mycelium_label),
            "canker": map_canker(canker_label),
            "terminal_shoot": map_terminal_shoot(terminal_shoot_label),
        }
        result = diagnose(inputs)

        # ---- Hero diagnosis card ----
        if result["confidence"] > 0 and result["diagnosis"] != "healthy":
            st.markdown(f"""
            <div class="diagnosis-hero">
                <h2>{result['diagnosis_label']}</h2>
                <div class="conf-badge">Confidence: {result['confidence']:.0%}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="diagnosis-hero no-disease">
                <h2>Healthy — No significant disease detected</h2>
                <div class="conf-badge" style="background:rgba(96,165,250,0.2);color:#93c5fd;">
                    No rules fired
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ---- Confidence scores as bar chart ----
        st.markdown("##### Disease Confidence Scores")
        sorted_scores = sorted(result["scores"].items(), key=lambda x: x[1], reverse=True)

        for key, score in sorted_scores:
            readable = DISEASE_LABELS.get(key, key)
            is_top = key == result["diagnosis"] and score > 0
            col_label, col_bar = st.columns([2, 3])
            with col_label:
                if is_top:
                    st.markdown(f"**🏆 {readable}**")
                else:
                    st.markdown(f"{readable}")
            with col_bar:
                st.progress(min(score, 1.0), text=f"{score:.0%}")

        # ---- Rules fired ----
        if result["rules_fired"]:
            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
            st.markdown("##### Rules That Fired")
            for rf in result["rules_fired"]:
                disease_readable = DISEASE_LABELS.get(rf["consequent"], rf["consequent"])
                st.markdown(f"""
                <div class="rule-card">
                    <span class="rule-strength">[{rf['strength']:.0%}]</span>
                    <span class="rule-desc">{rf['description']}</span><br>
                    <span class="rule-disease">{disease_readable}</span>
                </div>
                """, unsafe_allow_html=True)

        with st.expander("📋 Input Summary"):
            st.json({
                "leaf_spot": leaf_spot_label, "leaf_coverage": leaf_coverage_label,
                "humidity": humidity_label, "location": location_label,
                "mycelium": mycelium_label, "canker": canker_label,
                "terminal_shoot": terminal_shoot_label,
            })
    else:
        st.info("Set symptom values above (or pick a preset) and click **Run Diagnosis**.")


# ================================================================== #
#  TAB 2: ML vs Fuzzy Comparison
# ================================================================== #
with tab2:
    st.markdown("""
    <div class="main-header">
        <h1>📊 ML vs Fuzzy Logic — Head-to-Head</h1>
        <p>Same problem (plant disease classification), two approaches, one dataset (UCI Soybean)</p>
    </div>
    """, unsafe_allow_html=True)

    results_dir = "results"
    comp_path = os.path.join(results_dir, "comparison.json")
    ml_path = os.path.join(results_dir, "ml_results.json")

    if not os.path.exists(comp_path):
        st.warning(
            "Comparison results not found. Run the pipeline first:\n\n"
            "```bash\npython compare.py\n```"
        )
    else:
        with open(comp_path) as f:
            comparison = json.load(f)
        with open(ml_path) as f:
            ml_results = json.load(f)

        fuzzy = comparison["fuzzy_system"]

        # ---- Key Metrics ----
        best_ml = max(comparison["ml_models"].items(), key=lambda x: x[1]["accuracy"])

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""
            <div class="metric-card metric-green">
                <div class="metric-label">Best ML ({best_ml[0]})</div>
                <div class="metric-value">{best_ml[1]['accuracy']:.1%}</div>
                <div class="metric-sub">All {fuzzy['total_classes']} classes</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-card metric-orange">
                <div class="metric-label">Fuzzy (covered)</div>
                <div class="metric-value">{fuzzy['accuracy_covered_only']:.1%}</div>
                <div class="metric-sub">{fuzzy['classes_covered']} of {fuzzy['total_classes']} classes</div>
            </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="metric-card metric-purple">
                <div class="metric-label">Fuzzy Training Data</div>
                <div class="metric-value">0</div>
                <div class="metric-sub">Expert knowledge only</div>
            </div>
            """, unsafe_allow_html=True)
        with m4:
            overlap_data = comparison.get("feature_overlap")
            overlap_count = overlap_data["overlap_count"] if overlap_data else "?"
            st.markdown(f"""
            <div class="metric-card metric-blue">
                <div class="metric-label">Feature Overlap</div>
                <div class="metric-value">{overlap_count}/10</div>
                <div class="metric-sub">ML top features in fuzzy rules</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ---- Comparison Table ----
        st.markdown("##### Detailed Comparison")

        table_rows = ""
        for name, res in comparison["ml_models"].items():
            table_rows += f"""
            <tr>
                <td><strong>{name}</strong></td>
                <td class="winner">{res['accuracy']:.1%}</td>
                <td>{res['macro_f1']:.1%}</td>
                <td>{fuzzy['total_classes']}/{fuzzy['total_classes']}</td>
                <td>302 samples</td>
                <td>❌ Black box</td>
            </tr>"""
        table_rows += f"""
        <tr>
            <td><strong>Fuzzy System</strong></td>
            <td>{fuzzy['accuracy_covered_only']:.1%}</td>
            <td>{fuzzy['macro_f1_covered_only']:.1%}</td>
            <td>{fuzzy['classes_covered']}/{fuzzy['total_classes']}</td>
            <td>0 samples</td>
            <td class="winner">✅ Full trace</td>
        </tr>"""

        st.markdown(f"""
        <table class="comp-table">
            <tr>
                <th>Model</th><th>Accuracy</th><th>Macro F1</th>
                <th>Classes</th><th>Training Data</th><th>Explainability</th>
            </tr>
            {table_rows}
        </table>
        """, unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ---- Per-Class Breakdown ----
        if "per_class_comparison" in comparison and comparison["per_class_comparison"]:
            st.markdown("##### Per-Disease Accuracy Breakdown")

            st.markdown("""
            <div class="insight-box">
                <h4>💡 Key Finding</h4>
                <p>The fuzzy system ties XGBoost at 100% on brown-spot and charcoal-rot
                (diseases with highly distinctive symptoms), but scores 0% on downy-mildew and
                frog-eye-leaf-spot — diseases that require subtle feature combinations the
                hand-crafted rules don't capture well.</p>
            </div>
            """, unsafe_allow_html=True)

            pc_img = os.path.join(results_dir, "per_class_comparison.png")
            if os.path.exists(pc_img):
                st.image(pc_img, use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ---- Charts row ----
        st.markdown("##### Model Performance")
        img_col1, img_col2 = st.columns(2)

        comp_img = os.path.join(results_dir, "comparison.png")
        if os.path.exists(comp_img):
            with img_col1:
                st.image(comp_img, caption="Accuracy & F1: ML vs Fuzzy",
                         use_container_width=True)

        acc_img = os.path.join(results_dir, "ml_accuracy_comparison.png")
        if os.path.exists(acc_img):
            with img_col2:
                st.image(acc_img, caption="ML Model Performance",
                         use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ---- Feature Overlap ----
        if overlap_data:
            st.markdown("##### Feature Overlap: Expert Intuition vs Data-Driven Importance")

            st.markdown(f"""
            <div class="insight-box">
                <h4>💡 Do experts pick the right features?</h4>
                <p>The fuzzy rules reference {len(overlap_data['fuzzy_rule_features'])} features.
                Of ML's top 10 most important features, <strong>{overlap_data['overlap_count']}
                are also used in the fuzzy rules</strong>. The overlapping features are:
                <strong>{', '.join(overlap_data['overlap_features'])}</strong>.
                However, ML's top features include <strong>{', '.join(overlap_data['ml_only_in_top'][:3])}</strong>
                which no fuzzy rule uses — suggesting expert knowledge has blind spots.</p>
            </div>
            """, unsafe_allow_html=True)

            fo_img = os.path.join(results_dir, "feature_overlap.png")
            if os.path.exists(fo_img):
                st.image(fo_img, use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ---- SHAP Analysis ----
        if comparison.get("shap_available"):
            st.markdown("##### SHAP Explainability: Making ML Interpretable")

            st.markdown("""
            <div class="insight-box">
                <h4>💡 Challenging the interpretability argument</h4>
                <p>The fuzzy system's main advantage is interpretability — you can trace
                exactly why a prediction was made. But SHAP (SHapley Additive exPlanations)
                shows that ML models <em>can</em> also be made interpretable, just at extra
                engineering cost. The plots below show which features drive each ML prediction.</p>
            </div>
            """, unsafe_allow_html=True)

            shap_col1, shap_col2 = st.columns(2)

            for model_slug in ["random_forest", "xgboost"]:
                model_label = model_slug.replace("_", " ").title()
                bar_img = os.path.join(results_dir, f"shap_bar_{model_slug}.png")
                summary_img = os.path.join(results_dir, f"shap_summary_{model_slug}.png")

                if os.path.exists(bar_img):
                    with shap_col1:
                        st.image(bar_img, caption=f"SHAP Importance - {model_label}",
                                 use_container_width=True)
                if os.path.exists(summary_img):
                    with shap_col2:
                        st.image(summary_img, caption=f"SHAP Summary - {model_label}",
                                 use_container_width=True)

            # Force plot
            force_img = os.path.join(results_dir, "shap_force_random_forest.png")
            if os.path.exists(force_img):
                st.markdown("##### Per-Sample Explanations")
                st.image(force_img,
                         caption="SHAP force plots: why the model made each prediction",
                         use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ---- Feature importance ----
        fi_img = os.path.join(results_dir, "feature_importance_random_forest.png")
        if os.path.exists(fi_img):
            with st.expander("Random Forest Feature Importance (sklearn)"):
                st.image(fi_img, use_container_width=True)

        # ---- Confusion matrices ----
        with st.expander("Confusion Matrices"):
            cm_cols = st.columns(3)
            for idx, model_name in enumerate(comparison["ml_models"]):
                cm_img = os.path.join(
                    results_dir,
                    f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
                )
                if os.path.exists(cm_img):
                    with cm_cols[idx % 3]:
                        st.image(cm_img, caption=f"{model_name}",
                                 use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ---- Trade-off Analysis ----
        st.markdown("##### The Trade-off")

        best_ml_entry = max(comparison["ml_models"].items(), key=lambda x: x[1]["accuracy"])
        best_ml_acc = f"{best_ml_entry[1]['accuracy']:.1%}"
        fuzzy_cov_acc = f"{fuzzy['accuracy_covered_only']:.1%}"
        n_total = fuzzy["total_classes"]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("##### ML Wins On")
            st.markdown(f"""
            - **Accuracy**: {best_ml_acc} vs {fuzzy_cov_acc}
            - **Coverage**: handles all {n_total} classes automatically
            - **Scalability**: adding new diseases just needs more labeled data
            - **No expert required**: learns patterns from data alone
            """)

        with col2:
            st.markdown("##### Fuzzy Wins On")
            st.markdown("""
            - **Interpretability**: every prediction shows exactly which rules fired and why
            - **Zero data**: works with 0 training samples — only expert knowledge
            - **Domain trust**: rules map to real pathology — a human expert can verify them
            - **Edge cases**: doesn't fail silently on out-of-distribution inputs
            """)

        st.info(
            "**Bottom line:** Use ML when you have labeled data and need maximum accuracy. "
            "Use fuzzy logic when you need explainability, have no data, or need "
            "domain experts to trust and verify the system."
        )


# ================================================================== #
#  TAB 3: How It Works
# ================================================================== #
with tab3:
    st.markdown("""
    <div class="main-header">
        <h1>🔬 How It Works</h1>
        <p>A look under the hood at both approaches</p>
    </div>
    """, unsafe_allow_html=True)

    # ---- Fuzzy System Architecture ----
    st.markdown("##### Fuzzy Inference Pipeline")
    st.markdown("""
    The eucalyptus diagnosis system uses a **manual fuzzy inference engine** — no centroid
    defuzzification, no single disease axis. Here's the pipeline:
    """)

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">1</div>
            <h4>Fuzzify</h4>
            <p>Each crisp input (e.g., canker type = 2) is mapped to a
            membership degree via triangular membership functions.
            "How much does this input belong to each linguistic term?"</p>
        </div>
        """, unsafe_allow_html=True)
    with s2:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">2</div>
            <h4>Evaluate Rules</h4>
            <p>25 expert rules are evaluated. Each rule's antecedent is a
            nested AND/OR tree. AND = min of sub-clauses, OR = max. The
            result is a firing strength (0.0 to 1.0).</p>
        </div>
        """, unsafe_allow_html=True)
    with s3:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">3</div>
            <h4>Aggregate</h4>
            <p>Rules are grouped by disease. Each disease gets the
            <strong>maximum</strong> firing strength across all its rules.
            This avoids the old bug of averaging unrelated categories.</p>
        </div>
        """, unsafe_allow_html=True)
    with s4:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">4</div>
            <h4>Diagnose</h4>
            <p>The disease with the highest confidence wins. If no rule
            fires at all, the tree is classified as Healthy. Every fired
            rule is reported for full transparency.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ---- Why Not Centroid? ----
    st.markdown("##### The Design Flaw That Was Fixed")
    st.markdown("""
    The original system placed **10 unrelated diseases on a single continuous axis** (indices 0-10)
    and used **centroid defuzzification**. This is mathematically nonsensical for categorical outputs.
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.error("""
        **Before (Broken)**

        If rules fire for Disease 2 (confidence 0.8) and Disease 6 (confidence 0.6),
        centroid defuzzification produces **Disease 4** — which no rule suggested.

        This is like averaging "flu" and "malaria" to get "pneumonia."
        """)
    with col2:
        st.success("""
        **After (Fixed)**

        Each disease gets an independent confidence score. Disease 2 = 0.8,
        Disease 6 = 0.6. The winner is Disease 2. No meaningless interpolation.

        Rules are declarative data structures — easy to inspect, test, and extend.
        """)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ---- ML Pipeline ----
    st.markdown("##### ML Pipeline")
    st.markdown("""
    The ML side is deliberately straightforward — the point is to show that
    **even basic ML crushes hand-crafted rules when data is available**.
    """)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">RF</div>
            <h4>Random Forest</h4>
            <p>200 trees, no tuning. Provides feature importance
            scores used for the overlap analysis with fuzzy rules.</p>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">XG</div>
            <h4>XGBoost</h4>
            <p>200 rounds, max_depth=6. Best accuracy (91.8%).
            SHAP TreeExplainer used for post-hoc explainability.</p>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">KN</div>
            <h4>K-Nearest Neighbors</h4>
            <p>k=5. Included as a non-tree baseline.
            Lowest accuracy (80.3%) but still beats fuzzy.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ---- Key Takeaway ----
    st.markdown("""
    <div class="insight-box">
        <h4>🎯 The Real Takeaway</h4>
        <p>This project isn't about declaring a winner. It's about understanding
        <strong>when each approach makes sense</strong>:</p>
        <p>• <strong>Have labeled data?</strong> Use ML. It will outperform hand-crafted rules almost always.<br>
        • <strong>Need transparency?</strong> Fuzzy rules are inherently interpretable — no post-hoc explanation needed.<br>
        • <strong>No data, but have domain experts?</strong> Fuzzy logic lets you encode expert knowledge directly.<br>
        • <strong>Want both?</strong> Use ML for triage, fuzzy rules for second-opinion on edge cases.</p>
    </div>
    """, unsafe_allow_html=True)
