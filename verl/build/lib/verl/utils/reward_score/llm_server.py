from fastapi import FastAPI, HTTPException, Depends, Header
from pydantic import BaseModel
from typing import List, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import uvicorn
import logging
from fastapi.middleware.cors import CORSMiddleware

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# API密钥
API_KEY = "abcde"  # 在生产环境中应该使用环境变量

# 创建FastAPI应用
app = FastAPI(title="LLM Scoring Server")

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 定义请求模型
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 8192
    temperature: float = 0.1
    top_p: float = 0.9
    repetition_penalty: float = 1.05

class BatchGenerateRequest(BaseModel):
    prompts: List[str]
    max_tokens: int = 8192
    temperature: float = 0.1
    top_p: float = 0.9
    repetition_penalty: float = 1.05

# 全局变量存储模型和tokenizer
model = None
tokenizer = None

def verify_api_key(x_api_key: str = Header(None, alias="X-API-Key")):
    """验证API密钥"""
    logger.info(f"Received API key: {x_api_key}")
    logger.info(f"Expected API key: {API_KEY}")
    if x_api_key != API_KEY:
        logger.error(f"Invalid API key received: {x_api_key}")
        raise HTTPException(
            status_code=403,
            detail="Invalid API key"
        )
    logger.info("API key verification successful")
    return x_api_key

def load_model():
    """加载模型和tokenizer"""
    global model, tokenizer
    
    model_path = "/map-vepfs/huggingface/models/Qwen2.5-14B-Instruct"
    logger.info(f"Loading model from {model_path}")
    
    try:
        # 加载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16  # 使用bfloat16以节省显存
        )
        
        logger.info("Model and tokenizer loaded successfully!")
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise e

@app.on_event("startup")
async def startup_event():
    """服务器启动时加载模型"""
    load_model()

@app.post("/generate")
async def generate(request: GenerateRequest, api_key: str = Depends(verify_api_key)):
    """单个生成请求"""
    try:
        # 准备输入
        inputs = tokenizer(request.prompt, return_tensors="pt").to(model.device)
        
        # 生成
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # 解码输出
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return {"text": generated_text}
        
    except Exception as e:
        logger.error(f"Error in generate: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_generate")
async def batch_generate(request: BatchGenerateRequest, api_key: str = Depends(verify_api_key)):
    """批量生成请求"""
    try:
        # 准备输入
        inputs = tokenizer(
            request.prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(model.device)
        
        # 生成
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # 解码输出
        generated_texts = [
            tokenizer.decode(output, skip_special_tokens=True)
            for output in outputs
        ]
        
        return {"texts": generated_texts}
        
    except Exception as e:
        logger.error(f"Error in batch_generate: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    # 启动服务器
    uvicorn.run(
        "llm_server:app",
        host="0.0.0.0",
        port=8000,
        workers=1  # 由于模型较大，建议只使用一个worker
    ) 