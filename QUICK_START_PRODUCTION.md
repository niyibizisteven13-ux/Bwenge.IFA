# Quick Production Deployment Guide

**Time to deploy:** ~15 minutes

## 1. Prepare Environment (5 min)

```bash
# Copy production environment template
cp .env.production.example .env.production

# Edit with your API keys
# Add: NVIDIA_NIM_API_KEY, GEMINI_API_KEY, TAVILY_API_KEY, etc.
nano .env.production
```

## 2. Verify Setup (3 min)

```bash
# Install dependencies
npm ci

# Run tests
npm run health:check

# Build for production
npm run build
```

## 3. Deploy (5 min)

### Option A: Docker (Recommended)
```bash
# Build and deploy
make prod-start

# View logs
make logs
```

### Option B: Manual
```bash
# Start Node.js server
NODE_ENV=production node dist/server.cjs
```

## 4. Verify Deployment (2 min)

```bash
# Check status
make ps

# Verify health
curl http://localhost:3000/health

# View logs
make logs
```

---

## Commands Reference

| Command | Purpose |
|---------|---------|
| `make build` | Build Docker image |
| `make deploy` | Start containers |
| `make prod-start` | Full deploy (build + start + verify) |
| `make prod-stop` | Stop and cleanup |
| `make logs` | View logs |
| `make health` | Run health checks |
| `make restart` | Restart containers |

---

## Environment Variables Needed

```bash
NVIDIA_NIM_ENABLED=1
NVIDIA_NIM_API_KEY=nvapi-<YOUR_KEY>
NVIDIA_NIM_BASE_URL=https://integrate.api.nvidia.com/v1

GEMINI_API_KEY=<YOUR_KEY>

TAVILY_API_KEY=<YOUR_KEY>

GOOGLE_SEARCH_API_KEY=<YOUR_KEY>
GOOGLE_SEARCH_CX=<YOUR_CX>

ALLOWED_ORIGINS=https://your-domain.com

NODE_ENV=production
PORT=3000
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `Cannot read directory` | Run as admin or fix permissions |
| `Port already in use` | `netstat -ano \| findstr :3000` and kill process |
| `Health check fails` | Verify API keys are set in `.env.production` |
| `Build fails` | Run `npm install` then `npm run build` |

For more help, see:
- `TROUBLESHOOTING.md`
- `DEPLOYMENT.md`
- `PRODUCTION_CHECKLIST.md`

---

**Good luck! 🚀**
