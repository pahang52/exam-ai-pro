import os, json
from typing import List, Optional
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app=FastAPI(title="EXAM AI PRO API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

class Request(BaseModel):
    provider: str="auto"
    text: str
    subject: str=""
    grade: str=""
    difficulty: str="balanced"
    count: int=18
    types: List[str]
    total_marks: float=20
    language: str="fa"
    exclude_sections: List[str]=[]

def prompt_for(x: Request):
    return f"""
شما طراح حرفه‌ای آزمون‌های آموزشی متوسطه هستید. فقط از متن اصلی داده‌شده سؤال بساز.
زبان فارسی و نگارش راست‌به‌چپ. موضوع: {x.subject}، پایه: {x.grade}، دشواری: {x.difficulty}.
تعداد دقیق: {x.count}؛ فقط این انواع: {', '.join(x.types)}.
بارم کل دقیقاً {x.total_marks} باشد. بارم سؤال‌ها عددی و مجموع آن دقیقاً ۲۰ شود.
سؤال‌ها مهم، استاندارد، روشن، بدون ابهام، غیرتکراری و منطبق با متن باشند.
برای تستی دقیقاً چهار گزینه و یک پاسخ صحیح بساز. برای جورکردنی، دو ستون جفت‌شدنی بده.
برای صحیح/غلط گزاره روشن بساز. برای جاخالی فقط جای خالی معنادار بساز.
پاسخ و برای تشریحی راهنمای تصحیح/روبرک کوتاه بده.
بخش‌های «بیشتر بدانیم»، پاورقی، زیرنویس تصاویر، شماره صفحه و هر متن غیر اصلی را نادیده بگیر.
خروجی فقط JSON معتبر با این ساختار باشد:
{{"questions":[{{"type":"true_false|fill_blank|multiple_choice|matching|short_answer|essay","question":"...","options":["..."],"answer":"...","mark":1}}]}}
محتوای منبع:
{x.text[:65000]}
"""

async def openai_compatible(base, key, model, prompt):
    if not base or not key or not model: raise ValueError("تنظیمات سرویس کامل نیست.")
    url=base.rstrip("/")+"/chat/completions"
    async with httpx.AsyncClient(timeout=180) as c:
        r=await c.post(url,headers={"Authorization":f"Bearer {key}"},json={"model":model,"temperature":0.3,"response_format":{"type":"json_object"},"messages":[{"role":"system","content":"Return valid JSON only."},{"role":"user","content":prompt}]})
        r.raise_for_status()
        content=r.json()["choices"][0]["message"]["content"]
        return json.loads(content)

@app.get("/api/health")
def health(): return {"ok":True,"service":"EXAM AI PRO"}

@app.post("/api/generate")
async def generate(x: Request):
    p=prompt_for(x)
    chosen=x.provider
    configs={
      "openai":(os.getenv("OPENAI_BASE_URL","https://api.openai.com/v1"),os.getenv("OPENAI_API_KEY"),os.getenv("OPENAI_MODEL","gpt-4o-mini")),
      "gemini":(os.getenv("GEMINI_OPENAI_BASE_URL","https://generativelanguage.googleapis.com/v1beta/openai"),os.getenv("GEMINI_API_KEY"),os.getenv("GEMINI_MODEL","gemini-2.0-flash")),
      "anthropic":(os.getenv("ANTHROPIC_OPENAI_COMPAT_BASE_URL"),os.getenv("ANTHROPIC_API_KEY"),os.getenv("ANTHROPIC_MODEL"))
    }
    order=["openai","gemini","anthropic"] if chosen=="auto" else [chosen]
    if chosen=="openai_compatible":
        order=["custom"]
        configs["custom"]=(os.getenv("CUSTOM_BASE_URL"),os.getenv("CUSTOM_API_KEY"),os.getenv("CUSTOM_MODEL"))
    errors=[]
    for name in order:
        try:
            result=await openai_compatible(*configs[name],p)
            qs=result.get("questions",[])
            if not qs: raise ValueError("مدل هیچ سؤالی برنگرداند.")
            # Normalize and enforce requested type whitelist.
            allowed=set(x.types)
            qs=[q for q in qs if q.get("type") in allowed][:x.count]
            if not qs: raise ValueError("نوع سؤال برگشتی با تنظیمات همخوان نیست.")
            total=sum(float(q.get("mark",0)) for q in qs)
            if abs(total-x.total_marks)>0.01:
                # Equal redistribution avoids presenting a false total.
                each=round(x.total_marks/len(qs),2)
                for q in qs: q["mark"]=each
                qs[-1]["mark"]=round(x.total_marks-sum(float(q["mark"]) for q in qs[:-1]),2)
            return {"provider_used":name,"questions":qs}
        except Exception as e:
            errors.append(f"{name}: {e}")
            if chosen!="auto": break
    raise HTTPException(502,detail="; ".join(errors))

