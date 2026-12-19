from pydantic import BaseModel, SecretStr


class DeepSeekCredential(BaseModel):
    api_key: SecretStr
    base_url: str = "https://api.deepseek.com"
