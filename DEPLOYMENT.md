# IFA Production Deployment Guide

## Overview

This guide covers deploying the IFA Independent Financial Agent to production. The application is a full-stack AI system combining Node.js backend, React frontend, and multiple LLM backends.

## Table of Contents

1. [Pre-Deployment Checklist](#pre-deployment-checklist)
2. [Environment Setup](#environment-setup)
3. [Security Hardening](#security-hardening)
4. [Building for Production](#building-for-production)
5. [Deployment Options](#deployment-options)
6. [Monitoring & Observability](#monitoring--observability)
7. [Troubleshooting](#troubleshooting)

---

## Pre-Deployment Checklist

Before deploying to production, complete ALL of the following:

### Security ✅

- [ ] **API Key Rotation**: Rotate ALL API keys (NVIDIA NIM, Google, Tavily, Alpha Vantage, HF Token)
- [ ] **Remove Credentials from Git**: Ensure `.env` is in `.gitignore` and no keys are in git history
  ```bash
  # Check for exposed secrets
  git log --all --oneline -- .env
  git log -p --all -S "nvapi-" -- .env
  ```
- [ ] **Generate Production Secret Key**:
  ```bash
  openssl rand -base64 32
  ```
- [ ] **HTTPS Certificate**: Obtain SSL/TLS certificate for your domain (Let's Encrypt recommended)
- [ ] **CORS Configuration**: Set `ALLOWED_ORIGINS` to your production domain only
- [ ] **Rate Limiting**: Review and configure `RATE_LIMIT_PER_MINUTE` and `MAX_CONCURRENT_REQUESTS`

### Infrastructure ✅

- [ ] **Node.js Version**: Verify Node.js 18+ is available
  ```bash
  node --version  # Should be v18.0.0 or higher
  ```
- [ ] **Disk Space**: Ensure adequate disk space for logs and data (minimum 10GB recommended)
- [ ] **Memory**: Server has sufficient RAM (minimum 4GB, 8GB+ recommended)
- [ ] **Network**: Firewall rules allow outbound HTTPS (ports 443) to NVIDIA NIM and other APIs
- [ ] **Database**: Set up production database if migrating from JSON (PostgreSQL recommended)

### Testing ✅

- [ ] **Run Full Test Suite**:
  ```bash
  npm run test:quality
  npm run test:stress
  npm run test:math-tool
  npm run test:general-knowledge
  ```
- [ ] **Health Check**:
  ```bash
  npm run health:check
  ```
- [ ] **Load Test**:
  ```bash
  npm run test:stress
  ```
- [ ] **Integration Testing**: Test all LLM backends and search providers

---

## Environment Setup

### 1. Create Production Environment File

```bash
# Copy template
cp .env.production.example .env.production

# Edit with your production values
nano .env.production
```

### 2. Production Environment Variables

**Critical variables to configure:**

```bash
# Server
NODE_ENV=production
PORT=3000
SECRET_KEY=<generate-with-openssl>

# Primary LLM - NVIDIA NIM
NVIDIA_NIM_ENABLED=1
NVIDIA_NIM_API_KEY=<your-production-key>
NVIDIA_NIM_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_NIM_MODEL=meta/llama-3.3-70b-instruct

# Fallback - Gemini
GEMINI_API_KEY=<your-production-key>

# Search
TAVILY_API_KEY=<your-production-key>
GOOGLE_SEARCH_API_KEY=<your-production-key>
GOOGLE_SEARCH_CX=<your-search-engine-id>

# Security
ALLOWED_ORIGINS=https://your-domain.com
HTTPS_ONLY=true

# Rate Limiting
RATE_LIMIT_PER_MINUTE=30
MAX_CONCURRENT_REQUESTS=5
```

### 3. Load Verification

```bash
# Verify environment loads correctly
node -e "require('dotenv').config({path:'.env.production'}); console.log('PORT:', process.env.PORT)"
```

---

## Security Hardening

### 1. HTTPS/TLS Configuration

Install Let's Encrypt certificate:

```bash
# Using certbot
sudo certbot certonly --standalone -d your-domain.com

# Update your reverse proxy (nginx example)
server {
    listen 443 ssl http2;
    ssl_certificate /etc/letsencrypt/live/your-domain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/your-domain.com/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;
}
```

### 2. Environment Isolation

```bash
# Create non-root user for app
sudo useradd -m -d /opt/ifa ifa

# Set proper permissions
sudo chown -R ifa:ifa /opt/ifa
sudo chmod 700 /opt/ifa
```

### 3. Disable Dangerous Features in Production

```bash
# .env.production
DEBUG=0
LOG_REQUESTS=0
ESOKO_USE_SELFBRAIN=0  # Disable Python integration if issues persist
```

### 4. API Key Protection

- Store keys in secrets management system (AWS Secrets Manager, HashiCorp Vault, etc.)
- Rotate keys monthly
- Monitor key usage
- Set up alerts for unusual API consumption

---

## Building for Production

### 1. Install Dependencies

```bash
npm ci  # Use ci instead of install for reproducible builds
```

### 2. Build Application

```bash
npm run build

# Verify build output
ls -lh dist/server.cjs
du -sh dist/
```

### 3. Verify Build Integrity

```bash
# Check that no secrets were bundled
grep -r "nvapi-\|AIza\|hf_" dist/ && echo "❌ SECRETS FOUND IN BUILD!" || echo "✅ No secrets in build"
```

---

## Deployment Options

### Option 1: Docker (Recommended)

Create `Dockerfile`:

```dockerfile
FROM node:18-alpine

WORKDIR /app

# Copy package files
COPY package*.json ./

# Install dependencies
RUN npm ci

# Copy built application
COPY dist ./dist
COPY src ./src
COPY public ./public

# Copy brain and data
COPY ifa_brain ./ifa_brain
COPY ifa_blueprint ./ifa_blueprint

# Non-root user
RUN addgroup -g 1001 -S nodejs && \
    adduser -S nodejs -u 1001
USER nodejs

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD node -e "require('http').get('http://localhost:3000/health', (r) => process.exit(r.statusCode === 200 ? 0 : 1))"

EXPOSE 3000
CMD ["node", "dist/server.cjs"]
```

Build and run:

```bash
docker build -t ifa:latest .
docker run -d \
  --name ifa \
  -p 3000:3000 \
  --env-file .env.production \
  -v /opt/ifa/data:/app/data \
  -v /opt/ifa/logs:/app/logs \
  ifa:latest
```

### Option 2: PM2 (Simple Production Manager)

```bash
# Install PM2
npm install -g pm2

# Create ecosystem config
cat > ecosystem.config.js << 'EOF'
module.exports = {
  apps: [{
    name: 'ifa',
    script: './dist/server.cjs',
    instances: 'max',
    exec_mode: 'cluster',
    env_production: {
      NODE_ENV: 'production',
      PORT: 3000
    },
    error_file: './logs/pm2-error.log',
    out_file: './logs/pm2-out.log',
    log_date_format: 'YYYY-MM-DD HH:mm:ss Z',
    merge_logs: true,
    max_memory_restart: '500M',
    watch: false,
    ignore_watch: ['node_modules', 'dist', 'logs']
  }]
};
EOF

# Start with PM2
pm2 start ecosystem.config.js --env production

# Monitor
pm2 monitor
pm2 logs

# Auto-restart on reboot
pm2 startup
pm2 save
```

### Option 3: Systemd Service

Create `/etc/systemd/system/ifa.service`:

```ini
[Unit]
Description=IFA Independent Financial Agent
After=network.target

[Service]
Type=simple
User=ifa
WorkingDirectory=/opt/ifa
Environment="PATH=/opt/ifa/node_modules/.bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin"
EnvironmentFile=/opt/ifa/.env.production
ExecStart=/usr/bin/node /opt/ifa/dist/server.cjs
Restart=always
RestartSec=10
StandardOutput=append:/opt/ifa/logs/ifa.log
StandardError=append:/opt/ifa/logs/ifa-error.log

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable ifa
sudo systemctl start ifa
sudo systemctl status ifa
```

---

## Monitoring & Observability

### 1. Health Checks

```bash
# Run health check
npm run health:check

# Manual health endpoint
curl http://localhost:3000/health
```

### 2. Logging

View logs:

```bash
# PM2 logs
pm2 logs ifa

# Systemd logs
sudo journalctl -u ifa -f

# Docker logs
docker logs -f ifa
```

Cleanup old logs:

```bash
npm run logs:cleanup
```

### 3. Monitoring Tools

Set up monitoring for:

- **CPU/Memory Usage**: htop, New Relic, DataDog
- **Request Latency**: APM tools
- **Error Tracking**: Sentry, Rollbar
- **API Rate Limits**: CloudFlare, AWS WAF

### 4. Log Aggregation

Example Datadog integration:

```javascript
// In server.ts
const datadog = require('@datadog/browser-core');
datadog.init({
  applicationId: 'YOUR_APP_ID',
  clientToken: 'YOUR_CLIENT_TOKEN',
  site: 'datadoghq.com',
  service: 'ifa-production',
  env: 'production'
});
```

---

## Troubleshooting

### Issue: Build Fails with "Cannot read directory"

**Solution:**
```bash
# Run as administrator on Windows
# Or fix file permissions:
sudo chmod -R 755 .
sudo chown -R $USER:$USER .
```

### Issue: NVIDIA NIM Timeout

**Solution:**
```bash
# Check connectivity
curl https://integrate.api.nvidia.com/v1/models -H "Authorization: Bearer YOUR_KEY"

# Increase timeout in .env
NVIDIA_NIM_TIMEOUT=45000
```

### Issue: High Memory Usage

**Solution:**
```bash
# Restart periodically with PM2
pm2 kill
pm2 start ecosystem.config.js --env production

# Or set max_memory_restart
max_memory_restart: '1G'
```

### Issue: Database Connection Fails

**Solution:**
```bash
# Test connection
psql -h your-db-host -U your-db-user -d ifa_production -c "SELECT 1"

# Check credentials in .env
echo $DATABASE_URL
```

### Issue: CORS Errors in Production

**Solution:**
```bash
# Update .env
ALLOWED_ORIGINS=https://your-domain.com,https://www.your-domain.com

# Verify server restart
pm2 restart ifa
```

---

## Performance Optimization

### 1. Enable Caching

```bash
# .env
REDIS_ENABLED=1
REDIS_URL=redis://localhost:6379
CACHE_TTL=3600
```

### 2. Database Optimization

```sql
-- Create indexes for common queries
CREATE INDEX idx_sessions_id ON sessions(id);
CREATE INDEX idx_evaluations_created ON evaluations(createdAt DESC);
```

### 3. Node.js Optimization

```bash
# Run with clustering
NODE_CLUSTER_WORKERS=auto node dist/server.cjs

# Or use PM2 cluster mode (configured above)
```

---

## Rollback Procedure

```bash
# Keep previous version
cp dist/server.cjs dist/server.cjs.v2
cp dist/server.cjs.backup dist/server.cjs

# Restart
pm2 restart ifa

# Verify
npm run health:check
```

---

## Support & Issues

For deployment issues:

1. Check logs: `npm run logs:view` or `pm2 logs ifa`
2. Run health check: `npm run health:check`
3. Verify environment: `node -e "console.log(process.env)"`
4. Test API endpoints manually with curl
5. Review [SCREENING_REPORT.md](SCREENING_REPORT.md) for known issues

---

**Last Updated:** 2026-07-04  
**Version:** Production v1.0
