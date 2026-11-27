# M6 ex02_fastapi_stream의 게이트웨이를 컨테이너로 실행하는 이미지
# 게이트웨이와 도우미 모듈이 쓰는 패키지만 설치(버전은 requirements.txt에 고정, 폐쇄망에서는 wheelhouse로 --offline 설치)
# 게이트웨이 파일은 빌드 인자 GATEWAY_FILE로 고름
#   기본: ex02_fastapi_stream_q.py (TODO 1, 2, 3을 채운 뒤 빌드)
#   정답 파일로 빌드: docker compose -f deploy/compose.yaml build --build-arg GATEWAY_FILE=ex02_fastapi_stream_sol.py
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv
WORKDIR /app
COPY deploy/gateway/requirements.txt ./
RUN uv pip install --system -r requirements.txt
ARG GATEWAY_FILE=ex02_fastapi_stream_q.py
COPY axlab_common.py serving_utils.py gateway_utils.py ./
COPY ${GATEWAY_FILE} ./gateway_app.py
EXPOSE 8090
CMD ["uvicorn", "gateway_app:app", "--host", "0.0.0.0", "--port", "8090"]
