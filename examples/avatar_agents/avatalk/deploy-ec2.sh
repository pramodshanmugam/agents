#!/bin/bash

# EC2 Deployment Script for Avatalk Agent
# This script sets up the Python environment and dependencies for running the agent on EC2

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../../" && pwd)"
VENV_PATH="$PROJECT_ROOT/.venv"

echo "🚀 Starting EC2 deployment setup for Avatalk Agent"
echo "Project root: $PROJECT_ROOT"

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.10 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "✓ Python version: $PYTHON_VERSION"

# Create virtual environment if it doesn't exist
if [ ! -d "$VENV_PATH" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv "$VENV_PATH"
    echo "✓ Virtual environment created at $VENV_PATH"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source "$VENV_PATH/bin/activate"

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install system dependencies if needed (for audio processing)
if command -v apt-get &> /dev/null; then
    echo "📥 Installing system dependencies..."
    sudo apt-get update -qq
    sudo apt-get install -y -qq \
        build-essential \
        python3-dev \
        portaudio19-dev \
        libasound2-dev \
        > /dev/null 2>&1 || true
fi

# Install Python dependencies
echo "📦 Installing Python dependencies..."
cd "$SCRIPT_DIR"
pip install -r requirements.txt

# Check if .env file exists
if [ ! -f "$SCRIPT_DIR/.env" ]; then
    echo "⚠️  Warning: .env file not found!"
    echo "📝 Creating .env file from template..."
    if [ -f "$SCRIPT_DIR/.env.example" ]; then
        cp "$SCRIPT_DIR/.env.example" "$SCRIPT_DIR/.env"
        echo "✓ Created .env file. Please edit it with your actual credentials."
    else
        echo "❌ .env.example not found. Please create .env file manually."
    fi
else
    echo "✓ .env file exists"
fi

# Check if knowledge base file exists
if [ ! -f "$SCRIPT_DIR/map_bengaluru_knowledgebase_v1.json" ]; then
    echo "⚠️  Warning: map_bengaluru_knowledgebase_v1.json not found!"
fi

echo ""
echo "✅ Deployment setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit $SCRIPT_DIR/.env with your actual credentials:"
echo "   - LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET"
echo "   - ELEVEN_API_KEY"
echo "   - AVATALK_WS_URL"
echo ""
echo "2. Test the agent locally:"
echo "   cd $SCRIPT_DIR"
echo "   source $VENV_PATH/bin/activate"
echo "   python agent_worker.py dev"
echo ""
echo "3. Set up as systemd service (optional):"
echo "   sudo cp avatalk-agent.service /etc/systemd/system/"
echo "   sudo systemctl daemon-reload"
echo "   sudo systemctl enable avatalk-agent"
echo "   sudo systemctl start avatalk-agent"
echo "   sudo systemctl status avatalk-agent"



