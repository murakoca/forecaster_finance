# scripts/populate_demo_data.py
import asyncio
import httpx

API_BASE = "http://localhost:8001/api/v1"

async def run_evaluation(task_id, prompt, model, tokens_in, tokens_out, duration):
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{API_BASE}/run",
            json={
                "task_id": task_id,
                "prompt": prompt,
                "model_name": model,
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "duration_seconds": duration,
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        return resp.json()

async def main():
    prompt = "Türkiye'nin başkenti neresidir? Kısaca açıkla."
    task_id = "geo_001"
    model = "llama3.1"
    
    budgets = [
        (50, 100, 5),
        (200, 400, 15),
        (500, 1000, 30),
        (1500, 3000, 60),
        (4000, 8000, 120),
    ]
    
    for i, (in_tok, out_tok, dur) in enumerate(budgets):
        print(f"Çalıştırma {i+1}/{len(budgets)}: in={in_tok}, out={out_tok}, dur={dur}s")
        try:
            result = await run_evaluation(task_id, prompt, model, in_tok, out_tok, dur)
            print(f"  ✅ Kalite: {result['quality']:.3f}")
        except Exception as e:
            print(f"  ❌ Hata: {e}")

if __name__ == "__main__":
    asyncio.run(main())