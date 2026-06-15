import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, roc_curve
import os
import zipfile
import tempfile

warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="ShopIntent AI · Purchase Prediction",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0a0e1a !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background: #0f1628 !important;
    border-right: 1px solid #1e2d4a;
}

[data-testid="stSidebar"] * { color: #c8d4e8 !important; }

.main-header {
    background: linear-gradient(135deg, #0f1628 0%, #162040 50%, #0f1628 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}

.header-eyebrow {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.18em;
    color: #38bdf8;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

.header-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: #f0f6ff;
    line-height: 1.2;
    margin-bottom: 0.5rem;
}

.header-subtitle {
    font-size: 0.95rem;
    color: #7a9cc4;
    line-height: 1.6;
    max-width: 540px;
}

.kpi-card {
    flex: 1;
    background: #0f1628;
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    position: relative;
    overflow: hidden;
}

.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #38bdf8, #6366f1);
    border-radius: 12px 12px 0 0;
}

.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    color: #5a7a9c;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}

.kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: #f0f6ff;
    line-height: 1;
}

.kpi-delta { font-size: 0.78rem; color: #34d399; margin-top: 0.3rem; }

.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.05rem;
    font-weight: 600;
    color: #c8d8f0;
    letter-spacing: 0.02em;
    margin: 1.5rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.pred-card {
    border-radius: 14px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}

.pred-card.buy {
    background: linear-gradient(135deg, #052e16 0%, #064e3b 100%);
    border: 1px solid #065f46;
}

.pred-card.no-buy {
    background: linear-gradient(135deg, #1e0a0a 0%, #2d1515 100%);
    border: 1px solid #4a1515;
}

.pred-icon { font-size: 2.8rem; margin-bottom: 0.5rem; }

.pred-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    margin-bottom: 0.3rem;
}

.pred-card.buy .pred-label { color: #34d399; }
.pred-card.no-buy .pred-label { color: #f87171; }

.pred-confidence {
    font-size: 2.5rem;
    font-weight: 700;
    font-family: 'Space Grotesk', sans-serif;
    color: #f0f6ff;
    margin-bottom: 0.2rem;
}

.pred-sublabel { font-size: 0.8rem; color: #7a9cc4; }

.model-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: #1a2744;
    border: 1px solid #2a4070;
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-size: 0.78rem;
    color: #38bdf8;
    font-weight: 500;
    margin-bottom: 1rem;
}

.dataframe { background: #0f1628 !important; color: #c8d4e8 !important; }

.stButton > button {
    background: linear-gradient(135deg, #1e40af, #4338ca) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.2s !important;
}

.stButton > button:hover { opacity: 0.85 !important; }
</style>
""", unsafe_allow_html=True)

FEATURES = [
    'Administrative', 'Administrative_Duration', 'Informational',
    'Informational_Duration', 'ProductRelated', 'ProductRelated_Duration',
    'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay',
    'Month', 'Browser', 'VisitorType', 'Weekend',
]

MONTH_MAP = {'Jan':1,'Feb':2,'Mar':3,'Apr':4,'May':5,'June':6,'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}
VISITOR_MAP = {'New Visitor':0,'Returning Visitor':1,'Other':2}

MODEL_FILES = {
    'Random Forest (Base)': 'random_forest_base.pkl',
    'Random Forest (Tuned)': 'random_forest_tuned.pkl',
    'Gradient Boosting (Tuned)': 'gradient_boosting_tuned.pkl',
    'Gradient Boosting (Base)': 'gradient_boosting_base.pkl',
    'Decision Tree (Tuned)': 'decision_tree_tuned.pkl',
    'Decision Tree (Base)': 'decision_tree_base.pkl',
    'AdaBoost': 'adaboost_model.pkl',
    'Logistic Regression': 'logistic_regression.pkl',
    'KNN': 'knn_model.pkl',
}

COLORS = {
    'accent': '#38bdf8',
    'accent2': '#6366f1',
    'green': '#34d399',
    'red': '#f87171',
    'bg': '#0f1628',
    'grid': '#1e2d4a',
    'text': '#c8d4e8',
    'muted': '#5a7a9c',
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor='#0f1628',
    plot_bgcolor='#0a0e1a',
    font=dict(family='Inter', color='#c8d4e8', size=12),
    margin=dict(l=20, r=20, t=40, b=20),
    xaxis=dict(gridcolor='#1e2d4a', linecolor='#1e2d4a', zerolinecolor='#1e2d4a'),
    yaxis=dict(gridcolor='#1e2d4a', linecolor='#1e2d4a', zerolinecolor='#1e2d4a'),
)

def _find_file(filename):
    if os.path.exists(filename):
        return ('direct', filename)
    for z in [f for f in os.listdir('.') if f.endswith('.zip')]:
        try:
            with zipfile.ZipFile(z, 'r') as zf:
                for n in zf.namelist():
                    if os.path.basename(n) == filename:
                        return ('zip', z, n)
        except Exception:
            pass
    return None

@st.cache_data
def load_data():
    csv_name = 'online_shoppers_intention.csv'
    result = _find_file(csv_name)
    if result is None:
        st.error(f"Cannot find {csv_name}")
        st.stop()
    if result[0] == 'direct':
        df = pd.read_csv(result[1])
    else:
        _, zip_path, inner = result
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open(inner) as f:
                df = pd.read_csv(f)
    df_enc = df.copy()
    df_enc['Month'] = df_enc['Month'].map(MONTH_MAP)
    df_enc['VisitorType'] = df_enc['VisitorType'].map({'New_Visitor':0,'Returning_Visitor':1,'Other':2})
    df_enc['Weekend'] = df_enc['Weekend'].astype(int)
    df_enc['Revenue'] = df_enc['Revenue'].astype(int)
    return df, df_enc

@st.cache_resource
def load_models():
    loaded = {}
    pkl_sources = {}
    for fname in os.listdir('.'):
        if fname.endswith('.pkl'):
            pkl_sources[fname] = ('direct', fname)
    for fname in os.listdir('.'):
        if fname.endswith('.zip'):
            try:
                with zipfile.ZipFile(fname, 'r') as zf:
                    for inner in zf.namelist():
                        if inner.endswith('.pkl'):
                            base = os.path.basename(inner)
                            if base not in pkl_sources:
                                pkl_sources[base] = ('zip', fname, inner)
            except Exception:
                pass
    for display_name, pkl_file in MODEL_FILES.items():
        src = pkl_sources.get(pkl_file)
        if src is None:
            continue
        try:
            if src[0] == 'direct':
                loaded[display_name] = joblib.load(src[1])
            else:
                _, zip_path, inner = src
                with zipfile.ZipFile(zip_path, 'r') as zf:
                    with zf.open(inner) as f:
                        data = f.read()
                with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp:
                    tmp.write(data)
                    tmp_path = tmp.name
                loaded[display_name] = joblib.load(tmp_path)
                os.unlink(tmp_path)
        except Exception:
            pass
    return loaded

@st.cache_data
def compute_metrics(_models, _df_enc):
    results = {}
    X = _df_enc[FEATURES]
    y = _df_enc['Revenue']
    for name, model in _models.items():
        try:
            preds = model.predict(X)
            probas = model.predict_proba(X)[:, 1]
            results[name] = {
                'Accuracy': round(accuracy_score(y, preds) * 100, 2),
                'AUC-ROC': round(roc_auc_score(y, probas) * 100, 2),
                'F1 Score': round(f1_score(y, preds) * 100, 2),
            }
        except Exception:
            pass
    return results

df_raw, df_enc = load_data()
models = load_models()
metrics = compute_metrics(models, df_enc)

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 1.5rem;">
        <div style="font-size:2rem;">🛒</div>
        <div style="font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.1rem; color:#f0f6ff;">ShopIntent AI</div>
        <div style="font-size:0.75rem; color:#5a7a9c; margin-top:0.2rem;">Purchase Prediction Engine</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Model Selection</div>', unsafe_allow_html=True)
    selected_model_name = st.selectbox("Active Model", list(models.keys()), index=0, label_visibility="collapsed")
    selected_model = models[selected_model_name]

    st.divider()

    admin = st.slider("Administrative Pages", 0, 27, 2)
    admin_dur = st.slider("Admin Duration (sec)", 0.0, 3400.0, 80.0, step=10.0)
    info = st.slider("Informational Pages", 0, 24, 1)
    info_dur = st.slider("Informational Duration (sec)", 0.0, 2550.0, 40.0, step=10.0)
    prod = st.slider("Product Related Pages", 0, 705, 20)
    prod_dur = st.slider("Product Duration (sec)", 0.0, 64000.0, 600.0, step=50.0)
    bounce = st.slider("Bounce Rate (%)", 0.0, 0.2, 0.02, step=0.005, format="%.3f")
    exit_rate = st.slider("Exit Rate (%)", 0.0, 0.2, 0.04, step=0.005, format="%.3f")
    page_val = st.slider("Page Value", 0.0, 361.0, 5.0, step=0.5)
    special_day = st.slider("Special Day Score", 0.0, 1.0, 0.0, step=0.2)
    month = st.selectbox("Month", list(MONTH_MAP.keys()), index=4)
    browser = st.selectbox("Browser", list(range(1, 14)), index=0)
    visitor_type = st.radio("Visitor Type", ["Returning Visitor", "New Visitor", "Other"], index=0)
    weekend = st.checkbox("Weekend Session", value=False)
    predict_btn = st.button("Run Prediction", use_container_width=True)

input_data = pd.DataFrame([{
    'Administrative': admin,
    'Administrative_Duration': admin_dur,
    'Informational': info,
    'Informational_Duration': info_dur,
    'ProductRelated': prod,
    'ProductRelated_Duration': prod_dur,
    'BounceRates': bounce,
    'ExitRates': exit_rate,
    'PageValues': page_val,
    'SpecialDay': special_day,
    'Month': MONTH_MAP[month],
    'Browser': browser,
    'VisitorType': VISITOR_MAP[visitor_type],
    'Weekend': int(weekend),
}])

st.markdown("""
<div class="main-header">
    <div class="header-eyebrow">UCI Machine Learning · E-commerce Analytics</div>
    <div class="header-title">Purchase Intent Prediction</div>
    <div class="header-subtitle">
        Real-time visitor scoring powered by ensemble ML models trained on 12,330 online shopping sessions.
    </div>
</div>
""", unsafe_allow_html=True)

total = len(df_raw)
buyers = df_raw['Revenue'].sum()
conv_rate = buyers / total * 100 if total else 0
top_model = max(metrics, key=lambda k: metrics[k]['AUC-ROC']) if metrics else "N/A"

c1, c2, c3, c4 = st.columns(4)
c1.markdown(f"<div class='kpi-card'><div class='kpi-label'>Total Sessions</div><div class='kpi-value'>{total:,}</div><div class='kpi-delta'>training dataset</div></div>", unsafe_allow_html=True)
c2.markdown(f"<div class='kpi-card'><div class='kpi-label'>Conversion Rate</div><div class='kpi-value'>{conv_rate:.1f}%</div><div class='kpi-delta'>{buyers:,} purchasers</div></div>", unsafe_allow_html=True)
c3.markdown(f"<div class='kpi-card'><div class='kpi-label'>Best Model AUC</div><div class='kpi-value'>{metrics[top_model]['AUC-ROC'] if metrics else 0}%</div><div class='kpi-delta'>{top_model}</div></div>", unsafe_allow_html=True)
c4.markdown(f"<div class='kpi-card'><div class='kpi-label'>Models Available</div><div class='kpi-value'>{len(models)}</div><div class='kpi-delta'>classifiers loaded</div></div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Prediction", "Model Comparison", "Data Insights", "Feature Importance"])

with tab1:
    left, right = st.columns([1.2, 1.4], gap="large")

    with left:
        st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="model-badge">🤖 {selected_model_name}</div>', unsafe_allow_html=True)

        try:
            proba = selected_model.predict_proba(input_data)[0]
            pred = selected_model.predict(input_data)[0]
            buy_prob = proba[1] * 100
            no_prob = proba[0] * 100

            if pred:
                st.markdown(f"""
                <div class="pred-card buy">
                    <div class="pred-icon">🛒</div>
                    <div class="pred-label">LIKELY TO PURCHASE</div>
                    <div class="pred-confidence">{buy_prob:.1f}%</div>
                    <div class="pred-sublabel">purchase probability</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="pred-card no-buy">
                    <div class="pred-icon">👤</div>
                    <div class="pred-label">UNLIKELY TO PURCHASE</div>
                    <div class="pred-confidence">{buy_prob:.1f}%</div>
                    <div class="pred-sublabel">purchase probability</div>
                </div>
                """, unsafe_allow_html=True)

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=buy_prob,
                number={'suffix': "%", 'font': {'size': 34, 'color': '#f0f6ff', 'family': 'Space Grotesk'}},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': COLORS['green'] if pred else COLORS['red'], 'thickness': 0.3},
                    'bgcolor': '#1e2d4a',
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 40], 'color': '#1a0a0a'},
                        {'range': [40, 60], 'color': '#1a1a0a'},
                        {'range': [60, 100], 'color': '#0a1a0a'},
                    ],
                    'threshold': {
                        'line': {'color': '#38bdf8', 'width': 2},
                        'thickness': 0.75,
                        'value': 50,
                    },
                },
                domain={'x': [0, 1], 'y': [0, 1]},
            ))
            fig_gauge.update_layout(
                paper_bgcolor='#0f1628',
                plot_bgcolor='#0a0e1a',
                font=dict(family='Inter', color='#c8d4e8'),
                margin=dict(l=20, r=20, t=20, b=0),
                height=260,
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                x=[no_prob, buy_prob],
                y=['No Purchase', 'Purchase'],
                orientation='h',
                marker=dict(color=[COLORS['red'], COLORS['green']], opacity=0.9),
                text=[f'{no_prob:.1f}%', f'{buy_prob:.1f}%'],
                textposition='auto',
                textfont=dict(color='white', size=13, family='Space Grotesk'),
            ))
            fig_bar.update_layout(
                paper_bgcolor='#0f1628',
                plot_bgcolor='#0a0e1a',
                font=dict(family='Inter', color='#c8d4e8', size=12),
                margin=dict(l=20, r=20, t=10, b=10),
                height=170,
                showlegend=False,
                xaxis=dict(range=[0, 100], showgrid=False, showticklabels=False, title=''),
                yaxis=dict(showgrid=False),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            st.markdown(f"""
            <div class="info-box">
                <strong>Analysis:</strong> This visitor is {'more' if pred else 'less'} likely to purchase.
                The model estimates <strong>{buy_prob:.1f}%</strong> purchase probability and
                <strong>{no_prob:.1f}%</strong> no-purchase probability.
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction error: {e}")

    with right:
        st.markdown('<div class="section-title">All Models — Current Input</div>', unsafe_allow_html=True)
        all_preds = []
        for name, model in models.items():
            try:
                p = model.predict_proba(input_data)[0][1] * 100
                pred_label = "Buy" if p >= 50 else "No Buy"
                all_preds.append({'Model': name, 'Buy Probability': round(p, 1), 'Verdict': pred_label})
            except:
                pass

        if all_preds:
            df_preds = pd.DataFrame(all_preds).sort_values('Buy Probability', ascending=False)
            st.dataframe(df_preds, use_container_width=True, hide_index=True, height=320)

            best_row = df_preds.iloc[0]
            st.markdown(f"""
            <div class="info-box">
                <strong>Best model on this input:</strong> {best_row['Model']} with
                <strong>{best_row['Buy Probability']}%</strong> purchase probability.
            </div>
            """, unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="section-title">Performance Leaderboard</div>', unsafe_allow_html=True)
    if metrics:
        metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={'index': 'Model'})
        metrics_df = metrics_df.sort_values('AUC-ROC', ascending=False).reset_index(drop=True)
        metrics_df.index = metrics_df.index + 1
        metrics_df.index.name = 'Rank'
        st.dataframe(metrics_df.style.background_gradient(subset=['Accuracy', 'AUC-ROC', 'F1 Score'], cmap='YlGn'), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            colors_list = [COLORS['accent'] if m == selected_model_name else COLORS['grid'] for m in metrics_df['Model']]
            fig_auc = go.Figure(go.Bar(
                x=metrics_df['AUC-ROC'],
                y=metrics_df['Model'],
                orientation='h',
                marker=dict(color=colors_list, opacity=0.85),
                text=[f"{v:.1f}%" for v in metrics_df['AUC-ROC']],
                textposition='auto',
                textfont=dict(color='white', size=11),
            ))
            fig_auc.update_layout(
                paper_bgcolor='#0f1628',
                plot_bgcolor='#0a0e1a',
                font=dict(family='Inter', color='#c8d4e8', size=12),
                margin=dict(l=20, r=20, t=40, b=20),
                height=380,
                showlegend=False,
                xaxis=dict(range=[40, 100], title='AUC-ROC (%)', gridcolor='#1e2d4a'),
                yaxis=dict(autorange='reversed', gridcolor='#1e2d4a'),
                title=dict(text='AUC-ROC Score by Model', font=dict(color='#c8d4e8', size=13)),
            )
            st.plotly_chart(fig_auc, use_container_width=True)

        with col2:
            categories = ['Accuracy', 'AUC-ROC', 'F1 Score']
            top3 = metrics_df.head(3)
            radar_colors = [COLORS['accent'], COLORS['green'], COLORS['accent2']]
            fig_radar = go.Figure()
            for i, row in top3.iterrows():
                vals = [row['Accuracy'], row['AUC-ROC'], row['F1 Score']]
                fig_radar.add_trace(go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=categories + [categories[0]],
                    fill='toself',
                    name=row['Model'],
                    line=dict(color=radar_colors[min(i, 2)], width=2),
                    fillcolor=radar_colors[min(i, 2)],
                    opacity=0.2,
                ))
            fig_radar.update_layout(
                paper_bgcolor='#0f1628',
                plot_bgcolor='#0a0e1a',
                font=dict(family='Inter', color='#c8d4e8', size=12),
                margin=dict(l=20, r=20, t=40, b=20),
                height=380,
                polar=dict(
                    bgcolor='#0a0e1a',
                    radialaxis=dict(visible=True, range=[40, 100], color='#5a7a9c', gridcolor='#1e2d4a', linecolor='#1e2d4a'),
                    angularaxis=dict(color='#c8d4e8', gridcolor='#1e2d4a', linecolor='#1e2d4a'),
                ),
                legend=dict(font=dict(color='#c8d4e8', size=11), bgcolor='#0f1628', bordercolor='#1e2d4a', borderwidth=1),
                title=dict(text='Top 3 Models — Radar', font=dict(color='#c8d4e8', size=13)),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        st.markdown('<div class="section-title">ROC Curves</div>', unsafe_allow_html=True)
        X_all = df_enc[FEATURES]
        y_all = df_enc['Revenue']
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(color='#5a7a9c', width=1, dash='dash'), name='Random Classifier'))
        for i, (name, model) in enumerate(models.items()):
            try:
                probas = model.predict_proba(X_all)[:, 1]
                fpr, tpr, _ = roc_curve(y_all, probas)
                auc = metrics.get(name, {}).get('AUC-ROC', 0)
                fig_roc.add_trace(go.Scatter(
                    x=fpr, y=tpr, mode='lines',
                    name=f'{name} ({auc:.1f}%)',
                    line=dict(color=['#38bdf8', '#34d399', '#6366f1', '#f59e0b', '#ec4899', '#a78bfa', '#60a5fa'][i % 7], width=2),
                    opacity=0.85,
                ))
            except:
                pass
        fig_roc.update_layout(
            paper_bgcolor='#0f1628',
            plot_bgcolor='#0a0e1a',
            font=dict(family='Inter', color='#c8d4e8', size=12),
            margin=dict(l=20, r=20, t=40, b=20),
            height=420,
            xaxis=dict(title='False Positive Rate', range=[0, 1], gridcolor='#1e2d4a'),
            yaxis=dict(title='True Positive Rate', range=[0, 1], gridcolor='#1e2d4a'),
            legend=dict(font=dict(color='#c8d4e8', size=10), bgcolor='#0f1628', bordercolor='#1e2d4a', borderwidth=1),
            title=dict(text='ROC Curves — All Models', font=dict(color='#c8d4e8', size=13)),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

with tab3:
    col1, col2 = st.columns(2)
    month_order = ['Feb','Mar','Apr','May','June','Jul','Aug','Sep','Oct','Nov','Dec']
    month_data = df_raw.groupby('Month').agg(Sessions=('Revenue','count'), Purchases=('Revenue','sum')).reindex([m for m in month_order if m in df_raw['Month'].unique()]).reset_index()
    month_data['Conv Rate'] = month_data['Purchases'] / month_data['Sessions'] * 100

    with col1:
        fig_month = go.Figure()
        fig_month.add_trace(go.Bar(x=month_data['Month'], y=month_data['Sessions'], name='Sessions', marker_color=COLORS['grid'], opacity=0.8))
        fig_month.add_trace(go.Bar(x=month_data['Month'], y=month_data['Purchases'], name='Purchases', marker_color=COLORS['accent'], opacity=0.9))
        fig_month.update_layout(
            paper_bgcolor='#0f1628',
            plot_bgcolor='#0a0e1a',
            font=dict(family='Inter', color='#c8d4e8', size=12),
            margin=dict(l=20, r=20, t=40, b=20),
            height=300,
            barmode='overlay',
            legend=dict(bgcolor='#0f1628', bordercolor='#1e2d4a', borderwidth=1, font=dict(color='#c8d4e8', size=10)),
            title=dict(text='Sessions & Purchases by Month', font=dict(color='#c8d4e8', size=13)),
        )
        st.plotly_chart(fig_month, use_container_width=True)

    with col2:
        fig_conv = go.Figure(go.Scatter(
            x=month_data['Month'], y=month_data['Conv Rate'],
            mode='lines+markers',
            line=dict(color=COLORS['green'], width=2.5),
            marker=dict(color=COLORS['green'], size=8, line=dict(color='#0a0e1a', width=2)),
            fill='tozeroy',
            fillcolor='rgba(52,211,153,0.08)',
        ))
        fig_conv.update_layout(
            paper_bgcolor='#0f1628',
            plot_bgcolor='#0a0e1a',
            font=dict(family='Inter', color='#c8d4e8', size=12),
            margin=dict(l=20, r=20, t=40, b=20),
            height=300,
            yaxis=dict(title='Conv Rate (%)', ticksuffix='%'),
            title=dict(text='Conversion Rate by Month', font=dict(color='#c8d4e8', size=13)),
        )
        st.plotly_chart(fig_conv, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="section-title">Visitor Type Distribution</div>', unsafe_allow_html=True)
        vtype = df_raw['VisitorType'].value_counts()
        fig_donut = go.Figure(go.Pie(
            labels=vtype.index,
            values=vtype.values,
            hole=0.55,
            marker=dict(colors=[COLORS['accent'], COLORS['accent2'], COLORS['muted']], line=dict(color='#0a0e1a', width=2)),
            textfont=dict(color='white', size=11),
        ))
        fig_donut.update_layout(
            paper_bgcolor='#0f1628',
            plot_bgcolor='#0a0e1a',
            font=dict(family='Inter', color='#c8d4e8', size=12),
            margin=dict(l=20, r=20, t=40, b=20),
            height=300,
            legend=dict(bgcolor='#0f1628', bordercolor='#1e2d4a', borderwidth=1, font=dict(color='#c8d4e8', size=10)),
            title=dict(text='Visitor Types', font=dict(color='#c8d4e8', size=13)),
            annotations=[dict(text=f'{len(df_raw):,}', x=0.5, y=0.5, showarrow=False, font=dict(size=20, color='#f0f6ff', family='Space Grotesk'), xanchor='center')],
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col4:
        st.markdown('<div class="section-title">Page Value Distribution</div>', unsafe_allow_html=True)
        buyers_pv = df_raw[df_raw['Revenue'] == True]['PageValues']
        non_buyers_pv = df_raw[df_raw['Revenue'] == False]['PageValues']
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(x=non_buyers_pv.clip(0, 100), name='No Purchase', marker_color=COLORS['red'], opacity=0.6, xbins=dict(start=0, end=100, size=5)))
        fig_hist.add_trace(go.Histogram(x=buyers_pv.clip(0, 100), name='Purchase', marker_color=COLORS['green'], opacity=0.7, xbins=dict(start=0, end=100, size=5)))
        fig_hist.update_layout(
            paper_bgcolor='#0f1628',
            plot_bgcolor='#0a0e1a',
            font=dict(family='Inter', color='#c8d4e8', size=12),
            margin=dict(l=20, r=20, t=40, b=20),
            height=300,
            barmode='overlay',
            xaxis=dict(title='Page Value (clipped at 100)', gridcolor='#1e2d4a'),
            yaxis=dict(title='Session Count', gridcolor='#1e2d4a'),
            legend=dict(bgcolor='#0f1628', bordercolor='#1e2d4a', borderwidth=1, font=dict(color='#c8d4e8', size=10)),
            title=dict(text='Page Value by Purchase Outcome', font=dict(color='#c8d4e8', size=13)),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown('<div class="section-title">Weekend vs Weekday Conversion</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    for col, label, flag in [(c1, 'Weekday', False), (c2, 'Weekend', True)]:
        sub = df_raw[df_raw['Weekend'] == flag]
        cv = sub['Revenue'].mean() * 100
        n = len(sub)
        with col:
            st.markdown(f"""
            <div class="kpi-card" style="text-align:center;">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{cv:.1f}%</div>
                <div class="kpi-delta">{n:,} sessions</div>
            </div>
            """, unsafe_allow_html=True)

with tab4:
    col1, col2 = st.columns([1.5, 1])

    with col1:
        st.markdown('<div class="section-title">Feature Importances — Random Forest (Base)</div>', unsafe_allow_html=True)
        rf_model = models.get('Random Forest (Base)')
        if rf_model and hasattr(rf_model, 'feature_importances_'):
            imps = rf_model.feature_importances_
            feat_imp = pd.DataFrame({'Feature': FEATURES, 'Importance': imps}).sort_values('Importance', ascending=True)
            fig_imp = go.Figure(go.Bar(
                x=feat_imp['Importance'],
                y=feat_imp['Feature'],
                orientation='h',
                marker=dict(color='#38bdf8', opacity=0.85),
                text=[f'{v:.3f}' for v in feat_imp['Importance']],
                textposition='auto',
                textfont=dict(color='white', size=10),
            ))
            fig_imp.update_layout(
                paper_bgcolor='#0f1628',
                plot_bgcolor='#0a0e1a',
                font=dict(family='Inter', color='#c8d4e8', size=12),
                margin=dict(l=20, r=20, t=40, b=20),
                height=500,
                showlegend=False,
                xaxis=dict(title='Importance Score', gridcolor='#1e2d4a'),
                title=dict(text='Feature Importance Scores', font=dict(color='#c8d4e8', size=13)),
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Feature Correlations</div>', unsafe_allow_html=True)
        numeric_features = [f for f in FEATURES if f not in ['Month', 'VisitorType', 'Weekend']]
        corr_with_target = df_enc[numeric_features + ['Revenue']].corr()['Revenue'].drop('Revenue').sort_values()
        fig_corr = go.Figure(go.Bar(
            x=corr_with_target.values,
            y=corr_with_target.index,
            orientation='h',
            marker=dict(color=['#34d399' if v > 0 else '#f87171' for v in corr_with_target.values], opacity=0.85),
            text=[f'{v:.3f}' for v in corr_with_target.values],
            textposition='auto',
            textfont=dict(color='white', size=10),
        ))
        fig_corr.update_layout(
            paper_bgcolor='#0f1628',
            plot_bgcolor='#0a0e1a',
            font=dict(family='Inter', color='#c8d4e8', size=12),
            margin=dict(l=20, r=20, t=40, b=20),
            height=400,
            showlegend=False,
            xaxis=dict(title='Correlation with Revenue', zeroline=True, zerolinecolor='#5a7a9c', gridcolor='#1e2d4a'),
            title=dict(text='Correlation with Purchase (Revenue)', font=dict(color='#c8d4e8', size=13)),
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("""
        <div class="info-box">
            <strong>PageValues</strong> is the strongest predictor of purchase intent.
            Sessions with high page values are more likely to convert.
            <br><br>
            <strong>BounceRates</strong> and <strong>ExitRates</strong> are negatively correlated with revenue.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">PageValues vs Exit Rate by Outcome</div>', unsafe_allow_html=True)
    sample_df = df_raw.sample(min(2000, len(df_raw)), random_state=42)
    fig_scatter = px.scatter(
        sample_df.assign(Revenue_Label=sample_df['Revenue'].map({True: 'Purchase', False: 'No Purchase'})),
        x='PageValues',
        y='ExitRates',
        color='Revenue_Label',
        color_discrete_map={'Purchase': COLORS['green'], 'No Purchase': COLORS['red']},
        opacity=0.55,
        labels={'PageValues': 'Page Value', 'ExitRates': 'Exit Rate'},
    )
    fig_scatter.update_layout(
        paper_bgcolor='#0f1628',
        plot_bgcolor='#0a0e1a',
        font=dict(family='Inter', color='#c8d4e8', size=12),
        margin=dict(l=20, r=20, t=40, b=20),
        height=350,
        legend=dict(bgcolor='#0f1628', bordercolor='#1e2d4a', borderwidth=1, font=dict(color='#c8d4e8', size=11)),
        title=dict(text='PageValues vs Exit Rate (2,000 sample)', font=dict(color='#c8d4e8', size=13)),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

st.markdown("""
<div style="text-align:center; padding:2rem 0 1rem; border-top:1px solid #1e2d4a; margin-top:2rem;">
    <div style="font-size:0.75rem; color:#3a5a7c;">
        ShopIntent AI · UCI Online Shoppers Intention Dataset · <span style="color:#38bdf8;">scikit-learn</span> + <span style="color:#6366f1;">Plotly</span> + <span style="color:#34d399;">Streamlit</span>
    </div>
</div>
""", unsafe_allow_html=True)