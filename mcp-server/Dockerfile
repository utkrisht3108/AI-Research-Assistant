FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY mcp_tool_server.py /app/mcp_tool_server.py

EXPOSE 9000

CMD ["fastmcp", "run", "mcp_tool_server.py:mcp", "--transport", "http", "--host", "0.0.0.0", "--port", "9000"]
