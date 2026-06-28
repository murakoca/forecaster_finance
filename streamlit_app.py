# streamlit_app.py
from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

# API base URL - backend'in çalıştığı adres
API_BASE = "http://localhost:8001/api/v1"

st.set_page_config(page_title="Inference Budget Evaluator", layout="wide")
st.title("🔬 Inference Budget Dashboard")

# ---------- Cache fonksiyonları ----------
@st.cache_data(ttl=60)
async def fetch_models() -> list[str]:
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{API_BASE}/models")
        resp.raise_for_status()
        return resp.json()

@st.cache_data(ttl=60)
async def fetch_tasks() -> list[str]:
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{API_BASE}/tasks")
        resp.raise_for_status()
        return resp.json()

@st.cache_data(ttl=60)
async def fetch_dashboard() -> list[dict[str, Any]]:
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{API_BASE}/dashboard/compare")
        resp.raise_for_status()
        return resp.json()

# ---------- Ana akış ----------
async def main():
    # 4 sekme
    tab0, tab1, tab2, tab3 = st.tabs([
        "🚀 Değerlendirme Çalıştır",
        "📊 Model Karşılaştırma",
        "📈 Elastikiyet Eğrisi",
        "💰 Bütçe Optimizasyonu"
    ])

    # ---------- TAB 0: Çalıştır ----------
    with tab0:
        st.header("Yeni Değerlendirme Çalıştır")
        st.markdown("Ollama üzerinden modeli çalıştırır, sonucu değerlendirir ve veritabanına kaydeder.")
        
        with st.form("run_form"):
            col1, col2 = st.columns(2)
            with col1:
                task_id = st.text_input("Görev ID", value="demo_math_01")
                prompt = st.text_area("Prompt (Görev metni)", 
                                      value="7 + 8 * 3 / 2 işleminin sonucu kaçtır? Adım adım açıkla.")
                model_name = st.text_input("Model Adı", value="llama3.1")
            with col2:
                input_tokens = st.number_input("Input Token (bütçe)", min_value=10, value=500, step=100)
                output_tokens = st.number_input("Output Token (bütçe)", min_value=10, value=1000, step=100)
                duration = st.number_input("Süre (saniye)", min_value=1.0, value=30.0, step=5.0)
                max_api_cost = st.number_input("Maks. API Maliyeti ($)", min_value=0.0, value=0.0, step=0.01)
            
            submitted = st.form_submit_button("🚀 Çalıştır")
            
            if submitted:
                payload = {
                    "task_id": task_id,
                    "prompt": prompt,
                    "model_name": model_name,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "duration_seconds": duration,
                    "max_api_cost": max_api_cost,
                }
                with st.spinner("Ollama çalışıyor, değerlendirme yapılıyor..."):
                    async with httpx.AsyncClient() as client:
                        try:
                            resp = await client.post(f"{API_BASE}/run", json=payload, timeout=120.0)
                            resp.raise_for_status()
                            data = resp.json()
                            st.success(f"✅ Başarılı! Kalite Skoru: **{data['quality']:.3f}**")
                            st.text(f"Çıktı (özet):\n{data['output']}")
                        except httpx.TimeoutException:
                            st.error("⏰ Zaman aşımı! Ollama çok yavaş veya çalışmıyor olabilir.")
                        except Exception as e:
                            st.error(f"❌ Hata: {e}")

    # ---------- TAB 1: Karşılaştırma ----------
    with tab1:
        st.header("Model KPI Karşılaştırması")
        with st.spinner("Veriler yükleniyor..."):
            kpi_data = await fetch_dashboard()
        if not kpi_data:
            st.warning("Henüz hiç çalıştırma yok. Lütfen önce değerlendirme yapın.")
        else:
            df = pd.DataFrame(kpi_data)
            # Metrikler
            cols = st.columns(4)
            cols[0].metric("Toplam Çalıştırma", df["total_runs"].sum())
            cols[1].metric("Başarı Oranı (ort)", f"{df['success_rate'].mean():.1%}")
            cols[2].metric("Ortalama Kalite", f"{df['avg_quality'].mean():.2f}")
            cols[3].metric("Toplam Maliyet", f"${df['total_cost'].sum():.2f}")

            st.dataframe(df, use_container_width=True)

            fig = px.bar(
                df,
                x="model",
                y=["success_rate", "avg_quality"],
                barmode="group",
                title="Model Başarı Oranı ve Kalite",
                labels={"value": "Skor", "variable": "Metrik"},
            )
            st.plotly_chart(fig, use_container_width=True)

    # ---------- TAB 2: Elastikiyet Eğrisi ----------
    with tab2:
        st.header("Bütçe-Kalite Eğrisi (Elastikiyet)")
        models = await fetch_models()
        tasks = await fetch_tasks()
        if not models or not tasks:
            st.warning("Önce en az bir model ve görev tanımlayın (Çalıştır sekmesinden).")
        else:
            col1, col2 = st.columns(2)
            with col1:
                selected_model = st.selectbox("Model", models)
            with col2:
                selected_task = st.selectbox("Görev", tasks)

            prompt_for_curve = st.text_input("Prompt (bu görev için)", 
                                             value="Türkiye'nin başkenti neresidir? Kısaca açıkla.")

            if st.button("Eğriyi Hesapla", type="primary"):
                with st.spinner("Çalıştırmalar yapılıyor (bu biraz zaman alabilir)..."):
                    async with httpx.AsyncClient() as client:
                        try:
                            resp = await client.post(
                                f"{API_BASE}/curves/generate",
                                json={"task_id": selected_task, 
                                      "prompt": prompt_for_curve,
                                      "model_name": selected_model, 
                                      "num_levels": 5},
                                timeout=180.0,
                            )
                            resp.raise_for_status()
                            curve_data = resp.json()
                        except Exception as e:
                            st.error(f"Hata: {e}")
                            st.stop()
                points = curve_data.get("points", [])
                if not points:
                    st.warning("Eğri oluşturulamadı.")
                else:
                    rows = []
                    for p in points:
                        budget = p["budget"]
                        rows.append({
                            "maliyet": budget["api_cost"],
                            "sure": budget["duration"],
                            "input_tokens": budget["input_tokens"],
                            "output_tokens": budget["output_tokens"],
                            "kalite": p["quality"],
                        })
                    df_curve = pd.DataFrame(rows)
                    fig2 = px.line(
                        df_curve,
                        x="maliyet",
                        y="kalite",
                        title=f"Elastikiyet Eğrisi – {selected_model} / {selected_task}",
                        labels={"maliyet": "Maliyet ($)", "kalite": "Kalite Skoru"},
                        markers=True,
                    )
                    st.plotly_chart(fig2, use_container_width=True)

    # ---------- TAB 3: Bütçe Optimizasyonu ----------
    with tab3:
        st.header("Hedef Kaliteye Göre Bütçe Önerisi")
        models = await fetch_models()
        tasks = await fetch_tasks()
        if not models or not tasks:
            st.warning("Önce en az bir model ve görev tanımlayın.")
        else:
            col1, col2, col3 = st.columns(3)
            with col1:
                model_opt = st.selectbox("Model", models, key="opt_model")
            with col2:
                task_opt = st.selectbox("Görev", tasks, key="opt_task")
            with col3:
                target_score = st.slider("Hedef Kalite Skoru", 0.0, 1.0, 0.8, 0.05)

            prompt_opt = st.text_input("Prompt (bu görev için)", 
                                       value="Türkiye'nin başkenti neresidir? Kısaca açıkla.",
                                       key="opt_prompt")

            if st.button("Bütçe Öner", type="primary"):
                with st.spinner("Optimizasyon yapılıyor..."):
                    async with httpx.AsyncClient() as client:
                        try:
                            resp = await client.post(
                                f"{API_BASE}/budget/suggest",
                                json={
                                    "task_id": task_opt,
                                    "prompt": prompt_opt,
                                    "model_name": model_opt,
                                    "target_quality": target_score,
                                },
                                timeout=60.0,
                            )
                            resp.raise_for_status()
                            suggestion = resp.json()
                        except Exception as e:
                            st.error(f"Hata: {e}")
                            st.stop()
                st.success("Önerilen bütçe:")
                st.json(suggestion)

# ---------- Çalıştır ----------
if __name__ == "__main__":
    asyncio.run(main())