#!/bin/bash
set -e

echo "🚀 Harvard Voice Assistant - Quick Deploy"
echo "========================================"

# Check if podman is installed
if ! command -v podman &> /dev/null; then
    echo "❌ Podman not found. Installing..."
    sudo apt update && sudo apt install -y podman podman-compose
fi

# Check if .env exists
if [ ! -f .env ]; then
    echo "📝 Creating .env file..."
    cp .env.example .env
    echo "⚠️  Please edit .env and add your OPENROUTER_API_KEY"
    read -p "Press Enter after editing .env..."
fi

# Build and start
echo "🏗️  Building containers..."
podman-compose build

echo "🚀 Starting services..."
podman-compose up -d

echo "⏳ Waiting for services to be ready..."
sleep 10

# Pull Ollama model
echo "📥 Pulling Ollama embedding model..."
podman exec harvard-assistant-ollama-1 ollama pull qwen3-embedding:8b || \
podman exec local-voice-ai-agent-ollama-1 ollama pull qwen3-embedding:8b

echo ""
echo "✅ Deployment complete!"
echo ""
echo "📊 Access points:"
echo "   - Gradio UI: http://$(hostname -I | awk '{print $1}'):7860"
echo "   - Qdrant: http://$(hostname -I | awk '{print $1}'):6333/dashboard"
echo ""
echo "📝 Useful commands:"
echo "   - View logs: podman-compose logs -f harvard-assistant"
echo "   - Stop: podman-compose down"
echo "   - Restart: podman-compose restart"
echo ""