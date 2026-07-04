# IFA Troubleshooting Guide

## Common Issues & Solutions

### Build & Deployment Issues

#### 1. "Cannot read directory '../..': Access is denied"

**Symptom:** Build fails with esbuild error about directory access.

**Root Cause:** File permissions or Windows permissions issue when bundling.

**Solutions:**

```bash
# Option 1: Run as administrator (Windows)
# - Right-click VS Code/Terminal and select "Run as administrator"

# Option 2: Fix file permissions (macOS/Linux)
chmod -R 755 .
chown -R $USER:$USER .

# Option 3: Clean and rebuild
npm run clean
npm install
npm run build

# Option 4: Check if vite.config.ts is readable
ls -la vite.config.ts
```

#### 2. "WebSocket server error: Port 24678 is already in use"

**Symptom:** Dev server fails to start, Vite HMR port conflict.

**Root Cause:** Lingering process from previous session or another app using the port.

**Solutions:**

```bash
# Windows: Find and kill process using port 24678
netstat -ano | findstr :24678
taskkill /PID <PID> /F

# macOS/Linux: Find and kill process
lsof -i :24678
kill -9 <PID>

# Clear npm/node processes
taskkill /F /IM node.exe
# or
killall node

# Restart dev server
npm run dev
```

---

### Python Integration Issues

#### 3. "SelfBrain ask failed; falling back to TypeScript brain"

**Symptom:** Python SelfBrain module gets SIGTERM signal, falls back to TypeScript.

**Root Cause:** Process timeout, memory issues, or Python environment problem.

**Solutions:**

```bash
# Check Python installation
python --version

# Verify required packages
pip list | grep -E "torch|transformers|tqdm"

# Test SelfBrain directly
python local_ai/selfbrain.py ask "Hello"

# If frozen/slow, increase timeout
# In server.ts: increase execFileAsync timeout parameter

# Reinstall Python dependencies
pip install --upgrade torch transformers tqdm

# Try direct execution
cd local_ai
python selfbrain.py ask "Test query"
```

**Permanent Fix:**

In `server.ts`, find the SelfBrain execution and increase timeout:

```typescript
// OLD (30 second timeout)
const { stdout } = await execFileAsync('python', [...args], { timeout: 30000 });

// NEW (60 second timeout)
const { stdout } = await execFileAsync('python', [...args], { timeout: 60000 });
```

#### 4. "ModuleNotFoundError: No module named 'torch'"

**Symptom:** Python scripts fail with missing PyTorch.

**Root Cause:** Python environment not set up or wrong Python version.

**Solutions:**

```bash
# Verify Python PATH
where python  # Windows
which python  # macOS/Linux

# Install PyTorch
pip install torch

# Install all requirements
pip install torch transformers tqdm

# Use virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux
pip install torch transformers tqdm
```

---

### API & Network Issues

#### 5. "Cannot reach NVIDIA NIM"

**Symptom:** NVIDIA_NIM requests timeout or return 401/403.

**Root Cause:** Invalid API key, network issue, or rate limiting.

**Solutions:**

```bash
# Test connectivity
curl https://integrate.api.nvidia.com/v1/models \
  -H "Authorization: Bearer YOUR_API_KEY"

# Verify API key is valid
echo $NVIDIA_NIM_API_KEY

# Check network
ping integrate.api.nvidia.com

# Verify in .env
NVIDIA_NIM_ENABLED=1
NVIDIA_NIM_API_KEY=nvapi-<valid-key>
NVIDIA_NIM_BASE_URL=https://integrate.api.nvidia.com/v1

# Test from Node
node -e "require('dotenv').config(); console.log('NIM Enabled:', process.env.NVIDIA_NIM_ENABLED); console.log('Key starts with:', process.env.NVIDIA_NIM_API_KEY?.substring(0,10))"
```

#### 6. Gemini Fallback Not Working

**Symptom:** Gemini endpoint returns 400 or invalid response.

**Root Cause:** Missing/invalid Gemini API key or quota exceeded.

**Solutions:**

```bash
# Get free Gemini API key
# https://aistudio.google.com/app/apikey

# Verify key in .env
GEMINI_API_KEY=YOUR_KEY_HERE

# Test Gemini key format
node -e "
const key = process.env.GEMINI_API_KEY;
console.log('Key exists:', !!key);
console.log('Key starts with AIza:', key?.startsWith('AIza'));
"
```

#### 7. Search Tools Not Working (Tavily/Google)

**Symptom:** Search queries return empty results or errors.

**Root Cause:** Invalid API keys or service quota exceeded.

**Solutions:**

```bash
# Tavily - test API
curl -X POST "https://api.tavily.com/search" \
  -H "Content-Type: application/json" \
  -d '{"api_key":"YOUR_KEY","query":"test"}'

# Google - test API
curl "https://www.googleapis.com/customsearch/v1?q=test&key=YOUR_KEY&cx=YOUR_CX"

# Check keys in .env
echo "Tavily:" $TAVILY_API_KEY
echo "Google Key:" $GOOGLE_SEARCH_API_KEY
echo "Google CX:" $GOOGLE_SEARCH_CX

# Verify .env is loaded
npm run health:check
```

---

### Performance Issues

#### 8. High CPU/Memory Usage

**Symptom:** Server becomes slow or unresponsive.

**Root Cause:** Memory leak, infinite loop, or model loading issue.

**Solutions:**

```bash
# Monitor resources
node --trace-warnings --trace-uncaught server.ts

# Profile memory
node --max_old_space_size=4096 dist/server.cjs

# Restart with PM2
pm2 restart ifa

# Check for memory leaks
pm2 monit

# Set memory limit
max_memory_restart: '1G'  # in PM2 config
```

#### 9. Slow Response Times

**Symptom:** API responses take 30+ seconds.

**Root Cause:** Network latency, model inference slow, or tool execution time.

**Solutions:**

```bash
# Increase timeouts
NVIDIA_NIM_TIMEOUT=45000
REQUEST_TIMEOUT=45000

# Monitor latency
npm run test:stress

# Check network
ping integrate.api.nvidia.com
tracert integrate.api.nvidia.com

# Enable local caching
REDIS_ENABLED=1
CACHE_TTL=3600
```

---

### Database Issues

#### 10. "Cannot read ifa_data.json"

**Symptom:** Error reading/writing to JSON data store.

**Root Cause:** File permissions or disk full.

**Solutions:**

```bash
# Check file permissions
ls -la ifa_data.json

# Fix permissions
chmod 644 ifa_data.json
chmod 755 .

# Check disk space
df -h

# Backup and repair
cp ifa_data.json ifa_data.json.backup
# Delete corrupted file
rm ifa_data.json
# Restart (creates new one)
npm run dev
```

---

### Rate Limiting Issues

#### 11. "Too Many Requests (429)"

**Symptom:** API returns 429 Too Many Requests.

**Root Cause:** Hit rate limit quota on API keys or too many requests.

**Solutions:**

```bash
# Decrease request rate in .env
RATE_LIMIT_PER_MINUTE=30

# Wait for rate limit to reset (usually 60 seconds)
# Then retry request

# Increase time between requests in code
await new Promise(resolve => setTimeout(resolve, 1000));

# Request API key upgrade
# https://www.alphavantage.co/ (stock data)
# https://tavily.com/ (search)
```

---

### Security Issues

#### 12. "Secrets Exposed in Code/Logs"

**Symptom:** API keys visible in console output or logs.

**Root Cause:** Logging API responses without sanitization.

**Solutions:**

```bash
# Never log API keys
console.log('Response:', response);  // BAD
console.log('Status: OK');  // GOOD

# Sanitize logs
const sanitize = (str) => str.replace(/nvapi-\w+/g, 'REDACTED');

# Rotate all exposed keys
# 1. https://console.cloud.google.com/
# 2. https://www.alphavantage.co/
# 3. https://tavily.com/
# 4. https://huggingface.co/
# 5. NGC dashboard

# Clean git history
git log --oneline | grep -i "env\|key"
```

---

### Development Issues

#### 13. "Vite/React Hot Module Replacement Not Working"

**Symptom:** Changes to React files don't reload automatically.

**Root Cause:** HMR disabled or port issue.

**Solutions:**

```bash
# Check if HMR is disabled
echo $DISABLE_HMR

# Re-enable HMR
unset DISABLE_HMR
npm run dev

# Check port availability
netstat -ano | findstr :5173

# Clear Vite cache
rm -rf node_modules/.vite
npm run dev
```

#### 14. "TypeScript Compilation Errors"

**Symptom:** `npm run lint` shows errors.

**Root Cause:** Type mismatches or missing type definitions.

**Solutions:**

```bash
# Check for errors
npm run lint

# Generate type definitions
npm install --save-dev @types/node @types/express

# Fix common issues
tsc --noEmit --pretty

# Force rebuild
npm run clean
npm install
npm run build
```

---

## Diagnostic Commands

Use these to diagnose issues:

```bash
# Run full health check
npm run health:check

# Check environment
node -e "require('dotenv').config(); console.log({
  NODE_ENV: process.env.NODE_ENV,
  PORT: process.env.PORT,
  NVIDIA_NIM: !!process.env.NVIDIA_NIM_API_KEY,
  GEMINI: !!process.env.GEMINI_API_KEY,
  TAVILY: !!process.env.TAVILY_API_KEY
})"

# Test LLM backends
npm run nim:test

# Test math tools
npm run test:math-tool

# Test quality
npm run test:quality

# Run stress test
npm run test:stress

# Check logs
npm run logs:cleanup

# View recent errors
tail -n 50 *.err.log

# Validate build
npm run build && echo "✅ Build OK"
```

---

## Getting Help

1. **Check logs first**: `tail -f logs/*.log`
2. **Run health check**: `npm run health:check`
3. **Review DEPLOYMENT.md**: Common production issues
4. **Check this file**: You're already here!
5. **Review SCREENING_REPORT.md**: Known issues and recommendations

For persistent issues:
- Provide full error message
- Include output of `npm run health:check`
- Include relevant .env settings (sanitized)
- Describe what was working before

---

**Last Updated:** 2026-07-04  
**Version:** 1.0
