# Pre-Deployment Production Checklist

Use this checklist before deploying IFA to production.

## ✅ Security Checklist

- [ ] **API Keys Rotated**
  - [ ] NVIDIA NIM API Key
  - [ ] Gemini API Key
  - [ ] Google Search API Key
  - [ ] Tavily API Key
  - [ ] Alpha Vantage API Key
  - [ ] Hugging Face Token
  - [ ] Command: Verify in dashboard that old keys are deleted

- [ ] **Environment Files Secured**
  - [ ] `.env` NOT in git repository
  - [ ] `.env.production` created from `.env.production.example`
  - [ ] `.env.production` NOT committed to git
  - [ ] All placeholder values replaced with production values
  - [ ] Command: `git log --all -p -- .env | grep -i "api\|key"` returns nothing

- [ ] **Secrets Generated**
  - [ ] SECRET_KEY generated (32 bytes): `openssl rand -base64 32`
  - [ ] Database password set (if using DB)
  - [ ] Redis password set (if using Redis)
  - [ ] All stored in secure secret manager

- [ ] **CORS & Security Headers**
  - [ ] `ALLOWED_ORIGINS` set to production domain
  - [ ] HTTPS enabled in production
  - [ ] Security headers configured in server.ts
  - [ ] Rate limiting enabled (RATE_LIMIT_PER_MINUTE configured)

- [ ] **Database Security**
  - [ ] Database password NOT in version control
  - [ ] Database backups automated
  - [ ] Database user has limited permissions
  - [ ] Test database connection

- [ ] **SSL/TLS Certificates**
  - [ ] Certificate obtained (Let's Encrypt)
  - [ ] Certificate renewed before expiry (set reminder)
  - [ ] Certificate properly configured in reverse proxy

---

## ✅ Infrastructure Checklist

- [ ] **Server Resources**
  - [ ] Disk space: minimum 10GB available
  - [ ] Memory: minimum 4GB available (`free -h`)
  - [ ] CPU: adequate for expected load
  - [ ] Network: outbound HTTPS working to all API endpoints

- [ ] **Node.js & Dependencies**
  - [ ] Node.js v18+ installed (`node --version`)
  - [ ] npm dependencies installed: `npm ci`
  - [ ] No security vulnerabilities: `npm audit`
  - [ ] Production dependencies only: remove devDependencies if needed

- [ ] **Python (if using SelfBrain)**
  - [ ] Python 3.8+ installed (`python --version`)
  - [ ] PyTorch installed (`pip list | grep torch`)
  - [ ] All Python dependencies installed: `pip install -r requirements.txt`
  - [ ] Direct test: `python local_ai/selfbrain.py ask "test"`

- [ ] **Firewall & Network**
  - [ ] Inbound: port 443 (HTTPS) open
  - [ ] Inbound: port 80 (HTTP redirect) open
  - [ ] Outbound: port 443 to integrate.api.nvidia.com
  - [ ] Outbound: port 443 to other API endpoints
  - [ ] Database port not publicly accessible

- [ ] **Monitoring & Logging**
  - [ ] Log directories exist with proper permissions
  - [ ] Log rotation configured
  - [ ] Disk space for logs monitored
  - [ ] Alerting configured for disk full

---

## ✅ Application Checklist

- [ ] **Build Process**
  - [ ] Build succeeds: `npm run build`
  - [ ] No build errors or warnings
  - [ ] Build output size reasonable: `du -sh dist/`
  - [ ] No secrets in build output: `grep -r "nvapi-\|AIza" dist/`

- [ ] **Tests Pass**
  - [ ] Quality regression: `npm run test:quality` ✅
  - [ ] Math tool test: `npm run test:math-tool` ✅
  - [ ] General knowledge test: `npm run test:general-knowledge` ✅
  - [ ] Stress test: `npm run test:stress` (20+ concurrent requests)
  - [ ] Health check: `npm run health:check` ✅

- [ ] **LLM Backends Online**
  - [ ] NVIDIA NIM connectivity verified
  - [ ] Gemini API key working
  - [ ] Search APIs responding
  - [ ] Fallback chain tested

- [ ] **Data Integrity**
  - [ ] `ifa_data.json` valid JSON: `jq . ifa_data.json`
  - [ ] Backup strategy in place
  - [ ] Data encryption at rest (if sensitive)

- [ ] **Performance**
  - [ ] Average response time < 5 seconds
  - [ ] P95 response time < 10 seconds
  - [ ] Memory usage stable after 1 hour runtime
  - [ ] No memory leaks: `node --trace-uncaught dist/server.cjs`

---

## ✅ Deployment Checklist

- [ ] **Deployment Method Selected**
  - [ ] Docker Compose (recommended)
  - [ ] PM2 with systemd
  - [ ] Cloud provider (Lambda, Cloud Run, etc.)
  - [ ] Custom deployment script

- [ ] **Docker Deployment (if using Docker)**
  - [ ] Docker installed: `docker --version`
  - [ ] Dockerfile builds successfully
  - [ ] Docker image scanned for vulnerabilities
  - [ ] docker-compose.prod.yml configured
  - [ ] Health check working in container

- [ ] **Reverse Proxy (nginx/Apache)**
  - [ ] Configured to forward to app port
  - [ ] HTTPS redirect working
  - [ ] SSL certificate properly configured
  - [ ] Compression enabled
  - [ ] Caching headers set appropriately

- [ ] **Process Manager (if not Docker)**
  - [ ] PM2 or systemd configured
  - [ ] Auto-restart on crash enabled
  - [ ] Auto-start on reboot enabled
  - [ ] Log files rotation configured
  - [ ] Memory limits set

- [ ] **Database Connection (if not using JSON)**
  - [ ] PostgreSQL running and accessible
  - [ ] Database created and initialized
  - [ ] Migrations applied
  - [ ] Connection string working
  - [ ] Automated backups configured

- [ ] **Cache Backend (if using Redis)**
  - [ ] Redis running and accessible
  - [ ] Password authentication working
  - [ ] Persistence enabled
  - [ ] Memory policy set appropriately
  - [ ] Backup strategy in place

---

## ✅ Monitoring & Observability

- [ ] **Logging**
  - [ ] Log files directory exists
  - [ ] Log rotation working
  - [ ] JSON logging enabled (production recommended)
  - [ ] Sensitive data NOT logged (API keys, passwords)
  - [ ] Log aggregation tool configured (optional)

- [ ] **Monitoring**
  - [ ] Uptime monitoring enabled (Pingdom, StatusPage, etc.)
  - [ ] Error tracking enabled (Sentry, Rollbar, etc.)
  - [ ] APM enabled (New Relic, DataDog, etc.) - optional
  - [ ] CPU/Memory monitoring active
  - [ ] Disk space monitoring active

- [ ] **Alerting**
  - [ ] High CPU alert threshold set
  - [ ] High memory alert threshold set
  - [ ] Disk full alert configured
  - [ ] Error rate alert configured
  - [ ] Response time alert configured
  - [ ] Alert channels verified (email, Slack, etc.)

- [ ] **Backup Strategy**
  - [ ] Daily backups automated
  - [ ] Backup retention policy set
  - [ ] Test restore procedure documented
  - [ ] Off-site backup copies stored
  - [ ] Backup integrity verified

---

## ✅ Documentation & Runbooks

- [ ] **Documentation Complete**
  - [ ] [DEPLOYMENT.md](DEPLOYMENT.md) reviewed
  - [ ] [TROUBLESHOOTING.md](TROUBLESHOOTING.md) reviewed
  - [ ] [SCREENING_REPORT.md](SCREENING_REPORT.md) reviewed
  - [ ] Architecture diagram created/updated
  - [ ] API documentation current

- [ ] **Runbooks Created**
  - [ ] Scaling procedure documented
  - [ ] Rollback procedure documented
  - [ ] Emergency restart procedure documented
  - [ ] Database recovery procedure documented
  - [ ] Key rotation procedure documented

- [ ] **Team Trained**
  - [ ] On-call procedures documented
  - [ ] Escalation procedure defined
  - [ ] Team trained on monitoring tools
  - [ ] Handoff documentation prepared

---

## ✅ Final Steps

- [ ] **Dry Run**
  - [ ] Deploy to staging environment first
  - [ ] Run through all production tests in staging
  - [ ] Verify monitoring and logging in staging
  - [ ] Load test staging environment

- [ ] **Production Deployment**
  - [ ] Schedule deployment window (off-hours if possible)
  - [ ] Notify relevant stakeholders
  - [ ] Have rollback plan ready
  - [ ] Deploy during business hours for monitoring
  - [ ] Verify deployment successful

- [ ] **Post-Deployment**
  - [ ] Monitor application logs closely (first 2 hours)
  - [ ] Monitor performance metrics
  - [ ] Verify all tests passing
  - [ ] Confirm no errors in logs
  - [ ] Send deployment notification to team

---

## Deployment Commands

```bash
# Local testing
npm run health:check
npm run test:quality
npm run test:stress

# Production deployment
make prod-start

# Monitor deployment
make logs

# Rollback (if needed)
docker-compose -f docker-compose.prod.yml rollback

# Check status
make ps
```

---

## Sign-Off

- **Deployment Ready:** ☐
- **Lead Developer:** _________________ Date: _______
- **DevOps:** _________________ Date: _______
- **Security Review:** _________________ Date: _______
- **Product Owner:** _________________ Date: _______

---

**Document Version:** 1.0  
**Last Updated:** 2026-07-04
