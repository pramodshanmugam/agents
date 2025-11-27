# Deploying Avatalk Agent on EC2

This guide will help you deploy the Avatalk LiveKit agent on an AWS EC2 instance.

## Prerequisites

1. **EC2 Instance Requirements:**
   - Ubuntu 20.04 or 22.04 (recommended)
   - Minimum 2 GB RAM
   - Python 3.10 or higher
   - Internet connectivity for API calls

2. **Required API Keys:**
   - LiveKit credentials (URL, API Key, API Secret)
   - ElevenLabs API key
   - Avatalk WebSocket URL

## Step-by-Step Deployment

### 1. Connect to Your EC2 Instance

```bash
ssh -i your-key.pem ubuntu@your-ec2-instance-ip
```

### 2. Clone the Repository

```bash
cd ~
git clone https://github.com/your-repo/agents.git
cd agents
```

### 3. Run the Deployment Script

```bash
cd examples/avatar_agents/avatalk
chmod +x deploy-ec2.sh
./deploy-ec2.sh
```

This script will:
- Create a Python virtual environment
- Install all required dependencies
- Set up system dependencies
- Create a `.env` file template

### 4. Configure Environment Variables

Edit the `.env` file with your actual credentials:

```bash
nano .env
```

Required variables:
```env
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=your_api_key
LIVEKIT_API_SECRET=your_api_secret
ELEVEN_API_KEY=your_elevenlabs_api_key
AVATALK_WS_URL=wss://your-avatalk-websocket-url
```

### 5. Test the Agent

Test that everything works before setting up as a service:

```bash
source ../../../../.venv/bin/activate
python agent_worker.py dev
```

You should see output indicating the agent is connecting to LiveKit.

Press `Ctrl+C` to stop the test.

### 6. Set Up as a Systemd Service (Production)

To run the agent as a background service that automatically starts on boot:

```bash
# Edit the service file to match your paths (if needed)
nano avatalk-agent.service

# Copy service file to systemd directory
sudo cp avatalk-agent.service /etc/systemd/system/

# Reload systemd daemon
sudo systemctl daemon-reload

# Enable the service to start on boot
sudo systemctl enable avatalk-agent

# Start the service
sudo systemctl start avatalk-agent

# Check service status
sudo systemctl status avatalk-agent

# View logs
sudo journalctl -u avatalk-agent -f
```

### 7. Service Management Commands

```bash
# Start the service
sudo systemctl start avatalk-agent

# Stop the service
sudo systemctl stop avatalk-agent

# Restart the service
sudo systemctl restart avatalk-agent

# Check status
sudo systemctl status avatalk-agent

# View logs (live)
sudo journalctl -u avatalk-agent -f

# View recent logs
sudo journalctl -u avatalk-agent -n 100
```

## Updating the Agent

When you need to update the code:

```bash
cd ~/agents
git pull

# Activate virtual environment
source .venv/bin/activate

# Update dependencies if needed
cd examples/avatar_agents/avatalk
pip install -r requirements.txt --upgrade

# Restart the service
sudo systemctl restart avatalk-agent
```

## Troubleshooting

### Service Won't Start

1. Check the service status:
   ```bash
   sudo systemctl status avatalk-agent
   ```

2. Check logs for errors:
   ```bash
   sudo journalctl -u avatalk-agent -n 50
   ```

3. Verify environment variables are set:
   ```bash
   cd ~/agents/examples/avatar_agents/avatalk
   cat .env
   ```

4. Test manually:
   ```bash
   source ../../../../.venv/bin/activate
   python agent_worker.py dev
   ```

### Connection Issues

- Verify your LiveKit URL and credentials are correct
- Check that your EC2 security group allows outbound HTTPS connections
- Ensure the EC2 instance can reach the LiveKit server and Avatalk WebSocket URL

### Dependencies Issues

If you encounter dependency installation errors:

```bash
# Update system packages
sudo apt-get update
sudo apt-get upgrade

# Reinstall dependencies
source ../../../../.venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

## Security Considerations

1. **Environment Variables**: Never commit `.env` files to version control
2. **API Keys**: Store API keys securely and rotate them regularly
3. **Firewall**: Configure EC2 security groups to allow only necessary traffic
4. **SSH Access**: Use key-based authentication and disable password login
5. **User Permissions**: The service runs as the `ubuntu` user by default - adjust if needed

## Monitoring

For production deployments, consider:

- Setting up CloudWatch logs or similar monitoring
- Adding health check endpoints
- Setting up alerts for service failures
- Monitoring API rate limits and usage

## Architecture Notes

The agent:
- Connects to LiveKit Cloud or self-hosted LiveKit server
- Uses Deepgram for speech-to-text (STT)
- Uses OpenAI GPT-4 for language understanding
- Uses ElevenLabs for text-to-speech (TTS)
- Integrates with Avatalk for avatar video rendering
- Loads the MAP Bengaluru knowledge base for museum information

## Support

For issues related to:
- **LiveKit Agents**: https://docs.livekit.io/agents/
- **Avatalk Plugin**: Check the plugin repository
- **Deployment Issues**: Check EC2 logs and service status



