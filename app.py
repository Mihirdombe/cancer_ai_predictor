import math
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Cancer Detection & Prognosis",
    page_icon="🧬",
    layout="wide"
)

st.title("Cancer Detection and Prognosis Projection System")
st.warning("Research demonstration only. Not a screening, diagnosis, or treatment tool. Use synthetic or de-identified demonstration data only.")

detection_tab, prognosis_tab = st.tabs(
    ["Cancer Detection", "Prognosis Projection"]
)


# ============================================================
# GENERAL MATH
# ============================================================

def sigmoid(x):

    if x >= 0:
        return 1 / (1 + math.exp(-x))

    ex = math.exp(x)
    return ex / (1 + ex)


def softplus(x):

    if x > 30:
        return x

    return math.log1p(math.exp(x))


def gaussian_log_pdf(x, mu, sigma):

    sigma = max(float(sigma), 1e-8)

    return (
        -math.log(math.sqrt(2 * math.pi) * sigma)
        - ((x - mu) ** 2) / (2 * sigma ** 2)
    )


# ============================================================
# DETECTION MODEL
# ============================================================

@st.cache_resource
def build_detection_model():

    dataset = load_breast_cancer()

    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    # 1 = malignant
    # 0 = benign
    y = pd.Series(
        1 - dataset.target,
        name="malignant"
    )

    scaler = StandardScaler()

    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns
    )

    # --------------------------------------------------------
    # COARSE-GRAIN FEATURE GROUPS
    # --------------------------------------------------------

    morphology_features = [
        c for c in X.columns
        if (
            "radius" in c
            or "perimeter" in c
            or "area" in c
        )
    ]

    structural_features = [
        c for c in X.columns
        if (
            "compactness" in c
            or "concavity" in c
            or "concave points" in c
        )
    ]

    heterogeneity_features = [
        c for c in X.columns
        if (
            "texture" in c
            or "smoothness" in c
            or "symmetry" in c
            or "fractal dimension" in c
        )
    ]

    # --------------------------------------------------------
    # 30 -> 3
    # --------------------------------------------------------

    macro = pd.DataFrame()

    macro["Morphology"] = X_scaled[
        morphology_features
    ].mean(axis=1)

    macro["Structural Irregularity"] = X_scaled[
        structural_features
    ].mean(axis=1)

    macro["Heterogeneity"] = X_scaled[
        heterogeneity_features
    ].mean(axis=1)

    benign = macro[y == 0]
    malignant = macro[y == 1]

    distributions = {}

    for variable in macro.columns:

        distributions[variable] = {

            "benign_mu":
                benign[variable].mean(),

            "benign_sigma":
                benign[variable].std(),

            "malignant_mu":
                malignant[variable].mean(),

            "malignant_sigma":
                malignant[variable].std()
        }

    malignant_prior = y.mean()

    # --------------------------------------------------------
    # REPRESENTATIVE CASES
    # --------------------------------------------------------

    malignant_center = malignant.mean()
    benign_center = benign.mean()

    malignant_distance = (
        (malignant - malignant_center) ** 2
    ).sum(axis=1)

    benign_distance = (
        (benign - benign_center) ** 2
    ).sum(axis=1)

    malignant_index = malignant_distance.idxmin()
    benign_index = benign_distance.idxmin()

    return {

        "X": X,
        "y": y,
        "scaler": scaler,

        "morphology_features":
            morphology_features,

        "structural_features":
            structural_features,

        "heterogeneity_features":
            heterogeneity_features,

        "distributions":
            distributions,

        "malignant_prior":
            malignant_prior,

        "malignant_example":
            X.loc[malignant_index],

        "benign_example":
            X.loc[benign_index]
    }


detection_model = build_detection_model()


def patient_to_macrostate(patient):

    patient_df = pd.DataFrame(
        [patient],
        columns=detection_model["X"].columns
    )

    scaled = pd.DataFrame(
        detection_model["scaler"].transform(
            patient_df
        ),
        columns=detection_model["X"].columns
    )

    morphology = scaled[
        detection_model["morphology_features"]
    ].mean(axis=1).iloc[0]

    structural = scaled[
        detection_model["structural_features"]
    ].mean(axis=1).iloc[0]

    heterogeneity = scaled[
        detection_model["heterogeneity_features"]
    ].mean(axis=1).iloc[0]

    return {

        "Morphology":
            morphology,

        "Structural Irregularity":
            structural,

        "Heterogeneity":
            heterogeneity
    }


# ============================================================
# CLINICAL CONTEXT
# ============================================================

# US female breast cancer incidence, 2000–2023, SEER-based study.
# https://pmc.ncbi.nlm.nih.gov/articles/PMC13379643/
INCIDENCE = {20:1.6,25:9.6,30:28.7,35:62.7,40:125.9,45:192.6,50:231.1,55:273.4,60:342.0,65:415.4,70:449.7,75:456.3,80:429.6,85:387.4,90:310.8}

def clinical_only_score(age, sex):
    group = min(90, int(age)//5*5)
    rate = INCIDENCE.get(group) if sex == "Female" else None
    return {"mode": "clinical", "probability": None if rate is None else -math.expm1(-rate/100000)}


def detect_with_fna(
    patient,
    age,
    family_history,
    breast_pain,
    nipple_changes
):

    macro = patient_to_macrostate(
        patient
    )

    prior = detection_model[
        "malignant_prior"
    ]

    prior_log_odds = math.log(
        prior / (1 - prior)
    )

    malignant_log = 0.0
    benign_log = 0.0

    contributions = {}

    for variable, value in macro.items():

        params = detection_model[
            "distributions"
        ][variable]

        cancer_value = gaussian_log_pdf(
            value,
            params["malignant_mu"],
            params["malignant_sigma"]
        )

        benign_value = gaussian_log_pdf(
            value,
            params["benign_mu"],
            params["benign_sigma"]
        )

        malignant_log += cancer_value
        benign_log += benign_value

        contributions[variable] = (
            cancer_value
            - benign_value
        )

    fna_log_odds = (
        prior_log_odds
        + malignant_log
        - benign_log
    )

    # Clinical inputs are collected but not used: their effects are untrained.
    final_log_odds = fna_log_odds

    return {

        "mode":
            "fna",

        "probability":
            sigmoid(final_log_odds),

        "macrostate":
            macro,

        "contributions":
            contributions,

        "fna_log_odds":
            fna_log_odds,

        "clinical_adjustment":
            0.0
    }


# ============================================================
# DETECTION UI
# ============================================================

with detection_tab:

    st.subheader("Patient Data")
    st.caption("Breast FNA research model, not a blood test. Clinical-only mode displays age-specific population incidence; FNA scoring is separate.")

    profile = st.radio(
        "Example",
        [
            "Lower-Risk Example",
            "Higher-Risk Example"
        ],
        horizontal=True
    )

    if profile == "Higher-Risk Example":

        default_fna = detection_model[
            "malignant_example"
        ].copy()

        default_age = 57
        default_family = "Yes"
        default_pain = "No"
        default_nipple = "Yes"

    else:

        default_fna = detection_model[
            "benign_example"
        ].copy()

        default_age = 39
        default_family = "No"
        default_pain = "No"
        default_nipple = "No"

    # --------------------------------------------------------
    # BASIC DATA
    # --------------------------------------------------------

    c1, c2, c3 = st.columns(3)

    with c1:

        age = st.number_input(
            "Age",
            min_value=10,
            max_value=100,
            value=default_age,
            key=f"age_{profile}"
        )

        sex = st.selectbox(
            "Sex",
            ["Female", "Male"],
            key=f"sex_{profile}"
        )

    with c2:

        family_history = st.selectbox(
            "Family History",
            ["No", "Yes"],
            index=(
                1
                if default_family == "Yes"
                else 0
            ),
            key=f"family_{profile}"
        )

        breast_pain = st.selectbox(
            "Breast Pain",
            ["No", "Yes"],
            index=(
                1
                if default_pain == "Yes"
                else 0
            ),
            key=f"pain_{profile}"
        )

    with c3:

        nipple_changes = st.selectbox(
            "Nipple / Skin Changes",
            ["No", "Yes"],
            index=(
                1
                if default_nipple == "Yes"
                else 0
            ),
            key=f"nipple_{profile}"
        )

    with st.expander("Specific clinical findings (research evidence)", expanded=True):
        lump = st.checkbox("Breast lump", key=f"lump_{profile}")
        discharge = st.checkbox("Nipple discharge", key=f"discharge_{profile}")
        retraction = st.checkbox("Nipple retraction", key=f"retraction_{profile}")
        st.caption("Published associations apply to women aged 40+ consulting UK primary care. They are not individual probabilities.")

    st.subheader("Clinical evidence")
    findings = []
    if family_history == "Yes":
        findings.append(("Family history", "Risk factor; magnitude depends on relatives and age"))
    if breast_pain == "Yes":
        findings.append(("Breast pain", "4.2 odds ratio (95% CI 3.0–6.0)"))
    if nipple_changes == "Yes":
        findings.append(("Nipple / skin changes", "Specify type; no single applicable odds ratio"))
    if lump:
        findings.append(("Breast lump", "110 odds ratio (95% CI 88–150)"))
    if discharge:
        findings.append(("Nipple discharge", "19 odds ratio (95% CI 8.6–41)"))
    if retraction:
        findings.append(("Nipple retraction", "26 odds ratio (95% CI 10–64)"))
    st.metric("Reported clinical findings (count, not risk)", len(findings))
    if findings:
        st.table(pd.DataFrame(findings, columns=["Finding", "Published association / context"]))
        if sex != "Female" or age < 40:
            st.info("The symptom study does not cover this demographic.")
        if breast_pain == "Yes" and sex == "Female" and age >= 40:
            ppv = 0.17 if age < 50 else 0.8 if age < 60 else 1.2 if age < 70 else 2.8
            st.metric("Published breast-pain PPV (age group)", f"{ppv:g}%")
            st.caption("Historical UK primary-care estimate for this symptom, not a combined or personalized probability.")
        st.caption("Associations are not multiplied: symptoms may be dependent and incidence is not diagnostic prevalence.")
    else:
        st.caption("No listed findings selected; this does not exclude cancer.")
    st.markdown("[Clinical evidence: Walker et al. (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4240152/)")

    # --------------------------------------------------------
    # OPTIONAL FNA
    # --------------------------------------------------------

    st.divider()

    use_fna = st.checkbox(
        "Include Fine-Needle Aspiration (FNA)",
        value=False
    )

    patient = None

    if use_fna:

        st.markdown("### FNA Sample")

        f1, f2, f3, f4 = st.columns(4)

        f1.metric(
            "Mean Radius",
            f"{default_fna['mean radius']:.2f}"
        )

        f2.metric(
            "Mean Texture",
            f"{default_fna['mean texture']:.2f}"
        )

        f3.metric(
            "Mean Concavity",
            f"{default_fna['mean concavity']:.3f}"
        )

        f4.metric(
            "Concave Points",
            f"{default_fna['mean concave points']:.3f}"
        )

        patient = {}

        with st.expander(
            "Edit 30 FNA Measurements"
        ):

            feature_names = list(
                detection_model["X"].columns
            )

            cols = st.columns(3)

            for i, feature in enumerate(
                feature_names
            ):

                with cols[i % 3]:

                    patient[feature] = (
                        st.number_input(
                            feature.title(),
                            value=float(
                                default_fna[
                                    feature
                                ]
                            ),
                            format="%.4f",
                            key=(
                                f"fna_"
                                f"{profile}_"
                                f"{feature}"
                            )
                        )
                    )

        if len(patient) == 0:
            patient = default_fna.to_dict()

    # --------------------------------------------------------
    # RUN DETECTION
    # --------------------------------------------------------

    detection_inputs = (profile, age, sex, family_history, breast_pain, nipple_changes, use_fna, tuple(patient.items()) if patient else ())

    if st.button(
        "Run Detection",
        type="primary",
        use_container_width=True
    ):

        if use_fna:

            result = detect_with_fna(
                patient,
                age,
                family_history,
                breast_pain,
                nipple_changes
            )

        else:

            result = clinical_only_score(age, sex)

        st.session_state[
            "detection_result"
        ] = result
        st.session_state["detection_inputs"] = detection_inputs

    # --------------------------------------------------------
    # DETECTION RESULTS
    # --------------------------------------------------------

    if "detection_result" in st.session_state and st.session_state.get("detection_inputs") == detection_inputs:

        result = st.session_state[
            "detection_result"
        ]

        probability = result[
            "probability"
        ]

        st.divider()

        if result["mode"] == "clinical":
            if probability is None:
                st.info("No matching incidence estimate in this reference dataset.")
            else:
                st.metric("Population reference: annual breast cancer incidence", f"{probability * 100:.4f}%")
                st.caption("Approximate one-year incidence for US women in the matching age group (SEER 2000–2023). Not the probability of currently having cancer or a personalized estimate. Clinical findings are shown separately above; no validated combined diagnostic probability is available.")
                st.markdown("[Source: SEER-based incidence study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13379643/)")
        else:
            st.metric("Uncalibrated FNA model score", f"{probability * 100:.2f}%")
            st.progress(float(probability))
            st.caption("Dataset-relative model output, not personal cancer probability. The training prior is the malignant fraction among sampled breast lesions, not general-population prevalence. The Gaussian model assumes conditional independence of the three macrostates.")

            # ----------------------------------------------
            # MACROSTATES
            # ----------------------------------------------

            st.subheader(
                "Coarse-Grained State"
            )

            macro = result[
                "macrostate"
            ]

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Morphology",
                f"{macro['Morphology']:.2f}"
            )

            m2.metric(
                "Structural Irregularity",
                f"{macro['Structural Irregularity']:.2f}"
            )

            m3.metric(
                "Heterogeneity",
                f"{macro['Heterogeneity']:.2f}"
            )

            # ----------------------------------------------
            # CONTRIBUTIONS
            # ----------------------------------------------

            contribution_df = pd.DataFrame(
                {
                    "Evidence":
                        result["contributions"]
                }
            )

            st.subheader(
                "Evidence Contribution"
            )

            st.bar_chart(
                contribution_df
            )

            # ----------------------------------------------
            # PERFORMANCE
            # ----------------------------------------------

            st.subheader("Model Information")
            st.caption("Performance has not been independently evaluated in this app. Previously hardcoded metrics have been removed.")

            r1, r2, r3 = st.columns(3)

            r1.metric(
                "Samples",
                "569"
            )

            r2.metric(
                "Raw Features",
                "30"
            )

            r3.metric(
                "Macrostates",
                "3"
            )

            with st.expander(
                "Detection Mathematics"
            ):

                st.latex(
                    r"""
                    s=
                    \begin{bmatrix}
                    M\\S\\H
                    \end{bmatrix}
                    """
                )

                st.latex(
                    r"""
                    \Lambda
                    =
                    \log
                    \frac{P(C)}
                    {1-P(C)}
                    +
                    \log p(s|C)
                    -
                    \log p(s|N)
                    """
                )

                st.latex(
                    r"""
                    P(C|s)
                    =
                    \frac{1}
                    {1+e^{-\Lambda}}
                    """
                )


# ============================================================
# PROGNOSIS BIOLOGICAL MODEL
# ============================================================

def biological_rates(
    proliferation,
    apoptosis,
    genomic_driver,
    microenvironment
):
    """
    Slower first-pass tumor kinetics.

    Rates are per day.
    """

    # Birth rate:
    # typical values roughly around 0.004-0.010/day
    B = softplus(
        -5.80
        + 0.90 * proliferation
        + 0.40 * genomic_driver
        + 0.25 * microenvironment
    )

    # Natural death rate
    D = softplus(
        -5.90
        + 1.00 * apoptosis
        + 0.25 * (
            1.0 - microenvironment
        )
    )

    return B, D


# ============================================================
# TREATMENT
# ============================================================

def treatment_parameters(
    treatment
):

    if treatment == "No Treatment":

        return {
            "strength": 0.0,
            "resistant_factor": 1.0
        }

    if treatment == "Treatment A":

        return {
            "strength": 0.0070,
            "resistant_factor": 0.18
        }

    if treatment == "Treatment B":

        return {
            "strength": 0.0055,
            "resistant_factor": 0.35
        }

    return {
        "strength": 0.0,
        "resistant_factor": 1.0
    }


def clone_growth_rates(
    B,
    D,
    genomic_driver,
    microenvironment,
    resistance,
    treatment,
    intensity
):

    params = treatment_parameters(
        treatment
    )

    treatment_strength = (
        params["strength"]
        * intensity
    )

    # --------------------------------------------------------
    # SENSITIVE CLONE
    # --------------------------------------------------------

    sensitive_response = sigmoid(
        3.0
        + 0.30 * genomic_driver
        + 0.15 * microenvironment
        - 2.50 * resistance
    )

    sensitive_treatment_death = (
        treatment_strength
        * sensitive_response
    )

    G_sensitive = (
        B
        - D
        - sensitive_treatment_death
    )

    # --------------------------------------------------------
    # RESISTANT CLONE
    # --------------------------------------------------------

    # Resistance has a fitness cost.
    resistant_birth = (
        B
        * (
            0.90
            + 0.03 * resistance
        )
    )

    resistant_response = (
        sensitive_response
        * params["resistant_factor"]
        * (
            1.0
            - 0.60 * resistance
        )
    )

    resistant_response = max(
        resistant_response,
        0.01
    )

    resistant_treatment_death = (
        treatment_strength
        * resistant_response
    )

    G_resistant = (
        resistant_birth
        - D
        - resistant_treatment_death
    )

    # Numerical safeguard against absurd prototype rates
    G_sensitive = float(
        np.clip(
            G_sensitive,
            -0.02,
            0.02
        )
    )

    G_resistant = float(
        np.clip(
            G_resistant,
            -0.02,
            0.02
        )
    )

    return (
        G_sensitive,
        G_resistant,
        sensitive_treatment_death,
        resistant_treatment_death
    )


# ============================================================
# LONGITUDINAL GROWTH
# ============================================================

def history_growth(
    previous_burden,
    current_burden,
    days
):

    previous_burden = max(
        previous_burden,
        1e-8
    )

    current_burden = max(
        current_burden,
        1e-8
    )

    days = max(
        days,
        1
    )

    G = (
        math.log(
            current_burden
            /
            previous_burden
        )
        /
        days
    )

    # Prevent one noisy measurement pair from
    # completely dominating the model.
    return float(
        np.clip(
            G,
            -0.01,
            0.01
        )
    )


# ============================================================
# PROGNOSIS SIMULATOR
# ============================================================

def simulate_prognosis(
    current_burden,
    previous_burden,
    days_between,

    proliferation,
    apoptosis,
    genomic_driver,
    microenvironment,
    resistance,

    treatment,
    treatment_intensity,

    resistant_fraction_start,
    mutation_rate,

    history_weight,
    noise_sigma,

    horizon_days,
    simulations
):

    # --------------------------------------------------------
    # BIOLOGICAL B AND D
    # --------------------------------------------------------

    B, D = biological_rates(
        proliferation,
        apoptosis,
        genomic_driver,
        microenvironment
    )

    (
        G_sensitive_raw,
        G_resistant_raw,
        treatment_death_sensitive,
        treatment_death_resistant
    ) = clone_growth_rates(
        B,
        D,
        genomic_driver,
        microenvironment,
        resistance,
        treatment,
        treatment_intensity
    )

    # --------------------------------------------------------
    # OBSERVED LONGITUDINAL G
    # --------------------------------------------------------

    G_history = history_growth(
        previous_burden,
        current_burden,
        days_between
    )

    # --------------------------------------------------------
    # INITIAL CLONAL STATE
    # --------------------------------------------------------

    pR = float(
        np.clip(
            resistant_fraction_start,
            0,
            1
        )
    )

    G_biology = (
        (1 - pR)
        * G_sensitive_raw

        +

        pR
        * G_resistant_raw
    )

    # --------------------------------------------------------
    # FUSE BIOLOGY + OBSERVED HISTORY
    # --------------------------------------------------------

    history_weight = float(
        np.clip(
            history_weight,
            0,
            1
        )
    )

    G_initial = (
        history_weight
        * G_history

        +

        (1 - history_weight)
        * G_biology
    )

    # Limit extreme initial rate
    G_initial = float(
        np.clip(
            G_initial,
            -0.015,
            0.015
        )
    )

    # Align clone rates with fused current observation
    correction = (
        G_initial
        - G_biology
    )

    G_sensitive = (
        G_sensitive_raw
        + correction
    )

    G_resistant = (
        G_resistant_raw
        + correction
    )

    G_sensitive = float(
        np.clip(
            G_sensitive,
            -0.02,
            0.02
        )
    )

    G_resistant = float(
        np.clip(
            G_resistant,
            -0.02,
            0.02
        )
    )

    # --------------------------------------------------------
    # TIME GRID
    # --------------------------------------------------------

    times = np.arange(
        0,
        horizon_days + 1,
        1
    )

    n = len(times)

    resistant_fraction = np.zeros(
        n
    )

    resistant_fraction[0] = pR

    average_G = np.zeros(
        n
    )

    average_G[0] = G_initial

    # --------------------------------------------------------
    # CLONAL EVOLUTION
    # --------------------------------------------------------

    for t in range(
        1,
        n
    ):

        pr = resistant_fraction[
            t - 1
        ]

        ps = 1 - pr

        G_bar = (
            ps * G_sensitive
            +
            pr * G_resistant
        )

        selection_term = (
            pr
            * (
                G_resistant
                - G_bar
            )
        )

        mutation_term = (
            mutation_rate
            * ps
        )

        dp = (
            selection_term
            + mutation_term
        )

        pr_new = np.clip(
            pr + dp,
            0,
            1
        )

        resistant_fraction[t] = (
            pr_new
        )

        average_G[t] = (
            (1 - pr_new)
            * G_sensitive

            +

            pr_new
            * G_resistant
        )

    # --------------------------------------------------------
    # STOCHASTIC TUMOR TRAJECTORIES
    # --------------------------------------------------------

    simulations = int(
        simulations
    )

    log_T = np.zeros(
        (
            simulations,
            n
        )
    )

    log_T[:, 0] = math.log(
        max(
            current_burden,
            1e-8
        )
    )

    rng = np.random.default_rng(
        42
    )

    for t in range(
        1,
        n
    ):

        noise = (
            noise_sigma
            * rng.normal(
                size=simulations
            )
        )

        log_T[:, t] = (
            log_T[:, t - 1]
            +
            average_G[t - 1]
            +
            noise
        )

        # Prevent numerical explosion in extreme manual inputs
        log_T[:, t] = np.clip(
            log_T[:, t],
            -10,
            10
        )

    trajectories = np.exp(
        log_T
    )

    # --------------------------------------------------------
    # QUANTILES
    # --------------------------------------------------------

    q05 = np.quantile(
        trajectories,
        0.05,
        axis=0
    )

    q25 = np.quantile(
        trajectories,
        0.25,
        axis=0
    )

    median = np.quantile(
        trajectories,
        0.50,
        axis=0
    )

    q75 = np.quantile(
        trajectories,
        0.75,
        axis=0
    )

    q95 = np.quantile(
        trajectories,
        0.95,
        axis=0
    )

    final = trajectories[
        :,
        -1
    ]

    # --------------------------------------------------------
    # OUTCOME CLASSIFICATION
    # --------------------------------------------------------

    progression = np.mean(
        final
        >
        current_burden
        * 1.20
    )

    regression = np.mean(
        final
        <
        current_burden
        * 0.80
    )

    stable = max(
        0.0,
        1.0
        - progression
        - regression
    )

    # --------------------------------------------------------
    # DOUBLING / HALVING TIME
    # --------------------------------------------------------

    doubling = None
    halving = None

    if G_initial > 1e-6:

        doubling = (
            math.log(2)
            /
            G_initial
        )

    elif G_initial < -1e-6:

        halving = (
            math.log(2)
            /
            abs(G_initial)
        )

    return {

        "B":
            B,

        "D":
            D,

        "treatment_death_sensitive":
            treatment_death_sensitive,

        "treatment_death_resistant":
            treatment_death_resistant,

        "G_history":
            G_history,

        "G_biology":
            G_biology,

        "G_initial":
            G_initial,

        "G_sensitive":
            G_sensitive,

        "G_resistant":
            G_resistant,

        "times":
            times,

        "resistant_fraction":
            resistant_fraction,

        "average_G":
            average_G,

        "q05":
            q05,

        "q25":
            q25,

        "median":
            median,

        "q75":
            q75,

        "q95":
            q95,

        "progression":
            progression,

        "stable":
            stable,

        "regression":
            regression,

        "doubling":
            doubling,

        "halving":
            halving
    }


# ============================================================
# PROGNOSIS UI
# ============================================================

with prognosis_tab:

    st.warning("Illustrative simulation with assumed, unvalidated biological rates and fictional treatments. Outcome percentages are simulated frequencies, not patient prognosis or treatment recommendations.")

    st.subheader(
        "Tumor State"
    )

    q1, q2, q3 = st.columns(3)

    with q1:

        current_burden = st.number_input(
            "Current Tumor Burden",
            min_value=0.01,
            value=1.00,
            step=0.05
        )

        previous_burden = st.number_input(
            "Previous Tumor Burden",
            min_value=0.01,
            value=0.95,
            step=0.05
        )

    with q2:

        days_between = st.number_input(
            "Days Between Measurements",
            min_value=1,
            value=60
        )

        proliferation_percent = st.slider(
            "Proliferation / Ki-67 (%)",
            0,
            100,
            45
        )

    with q3:

        apoptosis_percent = st.slider(
            "Cell-Death Activity (%)",
            0,
            100,
            35
        )

        treatment = st.selectbox(
            "Treatment",
            [
                "No Treatment",
                "Treatment A",
                "Treatment B"
            ]
        )


    # --------------------------------------------------------
    # BIOLOGICAL STATE
    # --------------------------------------------------------

    st.subheader(
        "Biological State"
    )

    b1, b2, b3 = st.columns(3)

    with b1:

        genomic_percent = st.slider(
            "Growth-Driver Activity (%)",
            0,
            100,
            45
        )

    with b2:

        environment_percent = st.slider(
            "Growth-Supporting Microenvironment (%)",
            0,
            100,
            50
        )

    with b3:

        resistance_percent = st.slider(
            "Treatment Resistance (%)",
            0,
            100,
            10
        )


    P = (
        proliferation_percent
        / 100
    )

    A = (
        apoptosis_percent
        / 100
    )

    C = (
        genomic_percent
        / 100
    )

    E = (
        environment_percent
        / 100
    )

    R = (
        resistance_percent
        / 100
    )


    # --------------------------------------------------------
    # TREATMENT INTENSITY
    # --------------------------------------------------------

    if treatment == "No Treatment":

        treatment_intensity = 0.0

    else:

        treatment_intensity = st.slider(
            "Treatment Intensity",
            0.0,
            1.0,
            0.80,
            0.05
        )


    # --------------------------------------------------------
    # ADVANCED SETTINGS
    # --------------------------------------------------------

    with st.expander(
        "Advanced Settings"
    ):

        resistant_fraction_start = (
            st.slider(
                "Initial Resistant Clone Fraction",
                0.0,
                0.50,
                0.01,
                0.01
            )
        )

        mutation_rate = st.number_input(
            "Resistance Transition Rate / Day",
            min_value=0.0,
            max_value=0.005,
            value=0.00002,
            step=0.00001,
            format="%.5f"
        )

        history_weight = st.slider(
            "Longitudinal History Weight",
            0.0,
            1.0,
            0.35,
            0.05
        )

        noise_sigma = st.slider(
            "Biological Noise σ",
            0.0,
            0.03,
            0.006,
            0.001
        )

        horizon_days = st.slider(
            "Projection Horizon",
            30,
            365,
            180,
            30
        )

        simulations = st.select_slider(
            "Simulations",
            [
                100,
                250,
                500,
                1000,
                2000
            ],
            value=1000
        )


    # --------------------------------------------------------
    # STATE DISPLAY
    # --------------------------------------------------------

    state1, state2, state3, state4, state5 = (
        st.columns(5)
    )

    state1.metric(
        "P",
        f"{P:.2f}"
    )

    state2.metric(
        "A",
        f"{A:.2f}"
    )

    state3.metric(
        "C",
        f"{C:.2f}"
    )

    state4.metric(
        "E",
        f"{E:.2f}"
    )

    state5.metric(
        "R",
        f"{R:.2f}"
    )


    # --------------------------------------------------------
    # RUN PROGNOSIS
    # --------------------------------------------------------

    if st.button(
        "Run Prognosis",
        type="primary",
        use_container_width=True
    ):

        prognosis = simulate_prognosis(

            current_burden=
                current_burden,

            previous_burden=
                previous_burden,

            days_between=
                days_between,

            proliferation=
                P,

            apoptosis=
                A,

            genomic_driver=
                C,

            microenvironment=
                E,

            resistance=
                R,

            treatment=
                treatment,

            treatment_intensity=
                treatment_intensity,

            resistant_fraction_start=
                resistant_fraction_start,

            mutation_rate=
                mutation_rate,

            history_weight=
                history_weight,

            noise_sigma=
                noise_sigma,

            horizon_days=
                horizon_days,

            simulations=
                simulations
        )

        st.session_state[
            "prognosis_result"
        ] = prognosis


    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    if "prognosis_result" in st.session_state:

        result = st.session_state[
            "prognosis_result"
        ]

        st.divider()

        st.subheader(
            "Growth Dynamics"
        )

        r1, r2, r3, r4 = st.columns(4)

        r1.metric(
            "Birth Rate B",
            f"{result['B']:.4f}/day"
        )

        r2.metric(
            "Natural Death D",
            f"{result['D']:.4f}/day"
        )

        r3.metric(
            "Observed G",
            f"{result['G_history']:.4f}/day"
        )

        r4.metric(
            "Estimated G",
            f"{result['G_initial']:.4f}/day"
        )


        # ----------------------------------------------------
        # STATE
        # ----------------------------------------------------

        if result["G_initial"] > 0.0005:

            st.error(
                "Projected growth"
            )

        elif result[
            "G_initial"
        ] < -0.0005:

            st.success(
                "Projected regression"
            )

        else:

            st.info(
                "Approximately stable"
            )


        # ----------------------------------------------------
        # DOUBLING / HALVING
        # ----------------------------------------------------

        if result[
            "doubling"
        ] is not None:

            st.metric(
                "Initial Doubling Time",
                f"{result['doubling']:.0f} days"
            )

        elif result[
            "halving"
        ] is not None:

            st.metric(
                "Initial Halving Time",
                f"{result['halving']:.0f} days"
            )


        # ----------------------------------------------------
        # TREATMENT RESPONSE
        # ----------------------------------------------------

        if treatment != "No Treatment":

            td1, td2 = st.columns(2)

            td1.metric(
                "Treatment Death — Sensitive",
                (
                    f"{result['treatment_death_sensitive']:.4f}/day"
                )
            )

            td2.metric(
                "Treatment Death — Resistant",
                (
                    f"{result['treatment_death_resistant']:.4f}/day"
                )
            )


        # ----------------------------------------------------
        # OUTCOMES
        # ----------------------------------------------------

        st.subheader(
            f"Outcome at {horizon_days} Days"
        )

        o1, o2, o3 = st.columns(3)

        o1.metric(
            "Progression",
            (
                f"{result['progression'] * 100:.1f}%"
            )
        )

        o2.metric(
            "Stable",
            (
                f"{result['stable'] * 100:.1f}%"
            )
        )

        o3.metric(
            "Regression",
            (
                f"{result['regression'] * 100:.1f}%"
            )
        )


        # ----------------------------------------------------
        # TUMOR TRAJECTORY
        # ----------------------------------------------------

        st.subheader(
            "Tumor Burden Projection"
        )

        trajectory_df = pd.DataFrame(
            {

                "Day":
                    result["times"],

                "5%":
                    result["q05"],

                "25%":
                    result["q25"],

                "Median":
                    result["median"],

                "75%":
                    result["q75"],

                "95%":
                    result["q95"]
            }
        ).set_index(
            "Day"
        )

        st.line_chart(
            trajectory_df
        )


        # ----------------------------------------------------
        # RESISTANCE
        # ----------------------------------------------------

        st.subheader(
            "Resistant Clone Fraction"
        )

        resistance_df = pd.DataFrame(
            {

                "Day":
                    result["times"],

                "Resistant Fraction":
                    result[
                        "resistant_fraction"
                    ]
            }
        ).set_index(
            "Day"
        )

        st.line_chart(
            resistance_df
        )


        # ----------------------------------------------------
        # G THROUGH TIME
        # ----------------------------------------------------

        st.subheader(
            "Net Growth Rate B − D"
        )

        growth_df = pd.DataFrame(
            {

                "Day":
                    result["times"],

                "B − D":
                    result["average_G"]
            }
        ).set_index(
            "Day"
        )

        st.line_chart(
            growth_df
        )


        # ----------------------------------------------------
        # CLONE FITNESS
        # ----------------------------------------------------

        f1, f2 = st.columns(2)

        f1.metric(
            "Sensitive Clone G",
            (
                f"{result['G_sensitive']:.4f}/day"
            )
        )

        f2.metric(
            "Resistant Clone G",
            (
                f"{result['G_resistant']:.4f}/day"
            )
        )


        # ----------------------------------------------------
        # MATH
        # ----------------------------------------------------

        with st.expander(
            "Prognosis Mathematics"
        ):

            st.latex(
                r"""
                G=B-D
                """
            )

            st.latex(
                r"""
                \frac{dT}{dt}
                =
                G(t)T(t)
                """
            )

            st.latex(
                r"""
                L(t)=\log T(t)
                """
            )

            st.latex(
                r"""
                dL_t
                =
                G(X_t,a_t)\,dt
                +
                \sigma\,dW_t
                """
            )

            st.latex(
                r"""
                G_{\mathrm{history}}
                =
                \frac{
                \log(T_t/T_{t-\Delta t})
                }{\Delta t}
                """
            )

            st.latex(
                r"""
                G_0
                =
                wG_{\mathrm{history}}
                +
                (1-w)G_{\mathrm{biology}}
                """
            )

            st.latex(
                r"""
                \frac{dp_R}{dt}
                =
                p_R(G_R-\bar G)
                +
                \mu(1-p_R)
                """
            )

            st.latex(
                r"""
                \bar G
                =
                (1-p_R)G_S
                +
                p_RG_R
                """
            )

            st.latex(
                r"""
                L_{t+\Delta t}
                =
                L_t
                +
                \bar G_t\Delta t
                +
                \sigma\sqrt{\Delta t}Z
                """
            )
