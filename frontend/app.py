import streamlit as st
import requests
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime

API_BASE = "http://localhost:8001/api/v1"

st.set_page_config(page_title="Inference Budget Evaluator", layout="wide")
st.title("🚀 Inference Budget Evaluator Dashboard")
st.markdown("Model karşılaştırması: Kalite / Maliyet / Süre dengesini anlık izleyin.")

# --- Sidebar: Global ayarlar ---
st.sidebar.header("📊 Panel Ayarları")
refresh = st.sidebar.button("🔄 Verileri Yenile")

# --- Ana sekmeler ---
tab1, tab2, tab3 = st.tabs(["📈 Model Karşılaştırma", "🧪 Tek Değerlendirme", "📉 Compute Elasticity Eğrisi"])

# ========== TAB 1: Dashboard (Karşılaştırma) ==========
with tab1:
    st.subheader("Model Bazlı KPI'lar")

    if refresh or "dashboard_data" not in st.session_state:
        with st.spinner("Veriler getiriliyor..."):
            resp = requests.get(f"{API_BASE}/dashboard")
            if resp.status_code == 200:
                st.session_state.dashboard_data = resp.json()["models"]
            else:
                st.error("Dashboard verisi alınamadı.")
                st.stop()

    df = pd.DataFrame(st.session_state.dashboard_data)
    if not df.empty:
        # KPI Kartları
        cols = st.columns(4)
        cols[0].metric("Toplam Model", df["model"].nunique())
        cols[1].metric("Ortalama Kalite", f"{df['avg_quality'].mean():.2f}")
        cols[2].metric("Toplam Maliyet ($)", f"{df['total_cost'].sum():.4f}")
        cols[3].metric("Toplam Süre (sn)", f"{df['total_duration'].sum():.2f}")

        # Bar Chart: Quality per Dollar
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=df["model"],
            y=df["quality_per_dollar"],
            name="Kalite / Dolar",
            marker_color="green",
        ))
        fig.add_trace(go.Bar(
            x=df["model"],
            y=df["quality_per_second"],
            name="Kalite / Saniye",
            marker_color="blue",
        ))
        fig.update_layout(barmode="group", title="Verimlilik Metrikleri")
        st.plotly_chart(fig, use_container_width=True)

        # Ham veri tablosu
        with st.expander("📋 Ham Veri"):
            st.dataframe(df.style.highlight_max(subset=["quality_per_dollar", "quality_per_second"], color="lightgreen"))
    else:
        st.info("Henüz hiç değerlendirme yapılmadı. Önce birkaç görev çalıştırın.")

# ========== TAB 2: Tek Değerlendirme ==========
with tab2:
    st.subheader("Yeni Değerlendirme Yap")

    col1, col2 = st.columns(2)
    with col1:
        task_id = st.text_input("Görev ID", "task1")
        prompt = st.text_area("Prompt", "Explain quantum computing in simple terms.")
        model_name = st.text_input("Model Adı", "llama3")
        provider = st.text_input("Provider", "ollama")

    with col2:
        input_tokens = st.number_input("Input Token Sınırı", 10, 5000, 100)
        output_tokens = st.number_input("Output Token Sınırı", 10, 5000, 200)
        duration = st.slider("Maks. Süre (sn)", 1.0, 120.0, 15.0, 0.5)
        max_retries = st.number_input("Maks. Retry", 0, 10, 1)
        max_tool_calls = st.number_input("Maks. Tool Call", 0, 20, 2)
        max_api_cost = st.number_input("Maks. API Maliyeti ($)", 0.001, 10.0, 0.05, format="%.4f")

    if st.button("▶️ Değerlendir", type="primary"):
        payload = {
            "task_id": task_id,
            "prompt": prompt,
            "model_name": model_name,
            "provider": provider,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "duration_seconds": duration,
            "max_retries": max_retries,
            "max_tool_calls": max_tool_calls,
            "max_agent_count": 1,
            "max_search_calls": 0,
            "max_api_cost": max_api_cost
        }
        with st.spinner("Değerlendiriliyor..."):
            r = requests.post(f"{API_BASE}/evaluate", json=payload)
        if r.status_code == 200:
            data = r.json()
            st.success("Değerlendirme tamamlandı!")
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Kalite", f"{data['quality']:.2f}")
            col_b.metric("Maliyet", f"${data['cost']:.4f}")
            col_c.metric("Süre", f"{data['duration']:.2f} sn")
            st.text_area("Model Yanıtı", data["output"], height=200)
            # Yan KPI'lar
            st.caption(f"Retry: {data['retries']}, Tool Call: {data['tool_calls']}")
        else:
            st.error(f"Hata: {r.text}")

# ========== TAB 3: Compute Elasticity Eğrisi ==========
with tab3:
    st.subheader("Compute Elasticity Eğrisi")
    st.markdown("Aynı görev için farklı bütçe seviyelerinde modelin kalitesini ölçer.")

    c_col1, c_col2 = st.columns(2)
    with c_col1:
        c_task_id = st.text_input("Görev ID", "task1", key="curve_task")
        c_prompt = st.text_area("Prompt", "Explain quantum computing.", key="curve_prompt")
        c_model = st.text_input("Model", "llama3", key="curve_model")
    with c_col2:
        c_provider = st.text_input("Provider", "ollama", key="curve_provider")
        levels = st.slider("Bütçe Seviyesi Sayısı", 2, 5, 3)

    if st.button("📈 Eğriyi Oluştur"):
        payload = {
            "task_id": c_task_id,
            "prompt": c_prompt,
            "model_name": c_model,
            "provider": c_provider,
            "levels": levels
        }
        with st.spinner("Bütçe seviyeleri test ediliyor..."):
            r = requests.post(f"{API_BASE}/curves", json=payload)
        if r.status_code == 200:
            curve_data = r.json()
            st.session_state.curve = curve_data
            st.metric("Elasticity Katsayısı", f"{curve_data['elasticity']:.4f}")
            # Grafik
            pts = pd.DataFrame(curve_data["points"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=pts["cost"],
                y=pts["quality"],
                mode="lines+markers",
                marker=dict(size=12),
                name="Kalite",
                hovertemplate="Maliyet: $%{x:.4f}<br>Kalite: %{y:.2f}"
            ))
            fig.update_layout(
                xaxis_title="Maliyet ($)",
                yaxis_title="Kalite Skoru",
                title=f"Compute Elasticity – {c_model}",
                yaxis_range=[0, 1]
            )
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("📊 Ham Noktalar"):
                st.dataframe(pts)
        else:
            st.error(f"Hata: {r.text}")

# Footer
st.sidebar.markdown("---")
st.sidebar.info("API: http://localhost:8001")
st.sidebar.text(f"Son güncelleme: {datetime.now().strftime('%H:%M:%S')}")