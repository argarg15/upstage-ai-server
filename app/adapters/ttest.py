import vertexai
from vertexai.generative_models import GenerativeModel

vertexai.init(project="capstone2-project-474209", location="us-central1")

# 1.5 말고 2.x 계열로 변경
model = GenerativeModel("gemini-2.0-flash")  # 또는 "gemini-2.5-flash"

resp = model.generate_content("안녕! Upstage 프로젝트 Vertex AI 테스트 중이야.")
print(resp.text)
