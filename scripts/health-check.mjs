#!/usr/bin/env node
/**
 * Health Check Utility
 * Verifies all LLM backends and services are operational
 * Run with: npm run health:check
 */

import https from 'https';
import http from 'http';
import dotenv from 'dotenv';

dotenv.config({ override: true });

const checks = [];
const results = {
  healthy: 0,
  warning: 0,
  failed: 0,
};

function makeRequest(url, timeout = 5000) {
  return new Promise((resolve) => {
    const startTime = Date.now();
    const protocol = url.startsWith('https') ? https : http;
    
    const req = protocol.get(url, { timeout }, (res) => {
      const elapsed = Date.now() - startTime;
      resolve({ status: res.statusCode, elapsed, error: null });
    });

    req.on('timeout', () => {
      req.destroy();
      resolve({ status: null, elapsed: timeout, error: 'Timeout' });
    });

    req.on('error', (err) => {
      const elapsed = Date.now() - startTime;
      resolve({ status: null, elapsed, error: err.message });
    });
  });
}

async function checkNvidiaNim() {
  if (process.env.NVIDIA_NIM_ENABLED !== '1') {
    return { status: 'SKIPPED', message: 'NVIDIA NIM not enabled' };
  }

  const baseUrl = process.env.NVIDIA_NIM_BASE_URL || 'https://integrate.api.nvidia.com/v1';
  const result = await makeRequest(`${baseUrl}/models`, 10000);
  
  if (result.error) {
    return { 
      status: 'FAILED', 
      message: `Cannot reach NVIDIA NIM: ${result.error}` 
    };
  }

  if (result.status === 200 || result.status === 401) {
    return { 
      status: 'OK', 
      message: `NVIDIA NIM reachable (${result.elapsed}ms)` 
    };
  }

  return { 
    status: 'WARNING', 
    message: `NVIDIA NIM returned status ${result.status}` 
  };
}

async function checkGemini() {
  if (!process.env.GEMINI_API_KEY) {
    return { status: 'SKIPPED', message: 'No Gemini API key configured' };
  }

  // Gemini doesn't have a free endpoint to check, so we just verify key exists
  const keyIsValid = process.env.GEMINI_API_KEY.startsWith('AIza');
  if (!keyIsValid) {
    return { status: 'WARNING', message: 'Gemini API key format looks invalid' };
  }

  return { status: 'OK', message: 'Gemini API key configured' };
}

async function checkTavily() {
  if (!process.env.TAVILY_API_KEY) {
    return { status: 'SKIPPED', message: 'Tavily not configured' };
  }

  // Just verify key exists
  return { 
    status: 'OK', 
    message: 'Tavily API key configured' 
  };
}

async function checkGoogle() {
  if (!process.env.GOOGLE_SEARCH_API_KEY) {
    return { status: 'SKIPPED', message: 'Google Search not configured' };
  }

  if (!process.env.GOOGLE_SEARCH_CX) {
    return { status: 'WARNING', message: 'Google Search key missing CX ID' };
  }

  return { status: 'OK', message: 'Google Search configured' };
}

async function checkAlphaVantage() {
  if (!process.env.ALPHA_VANTAGE_API_KEY) {
    return { status: 'SKIPPED', message: 'Alpha Vantage not configured' };
  }

  return { status: 'OK', message: 'Alpha Vantage key configured' };
}

async function checkColabModel() {
  if (process.env.COLAB_MODEL_ENABLED !== '1') {
    return { status: 'SKIPPED', message: 'Colab model not enabled' };
  }

  const url = process.env.COLAB_MODEL_URL || 'http://127.0.0.1:5002';
  const result = await makeRequest(`${url}/health`, 5000);

  if (result.error) {
    return { 
      status: 'FAILED', 
      message: `Colab model unreachable: ${result.error}` 
    };
  }

  return { 
    status: 'OK', 
    message: `Colab model ready (${result.elapsed}ms)` 
  };
}

async function checkNode() {
  const version = process.version;
  const versionMatch = version.match(/\d+\.\d+/);
  const majorMinor = versionMatch ? parseInt(versionMatch[0].split('.')[0]) : 0;

  if (majorMinor < 18) {
    return { 
      status: 'WARNING', 
      message: `Node ${version} is old (recommended: v18+)` 
    };
  }

  return { status: 'OK', message: `Node ${version}` };
}

async function checkEnvironment() {
  const requiredKeys = [
    'NVIDIA_NIM_API_KEY',
    'TAVILY_API_KEY',
    'GOOGLE_SEARCH_API_KEY',
  ];

  const missing = requiredKeys.filter(key => !process.env[key]);

  if (missing.length > 0) {
    return { 
      status: 'WARNING', 
      message: `Missing keys: ${missing.join(', ')}` 
    };
  }

  return { status: 'OK', message: 'Required API keys configured' };
}

async function runChecks() {
  console.log('\n🏥 IFA Health Check\n');
  console.log('═'.repeat(50));

  const checkList = [
    { name: 'Node.js Version', fn: checkNode },
    { name: 'Environment Config', fn: checkEnvironment },
    { name: 'NVIDIA NIM Backend', fn: checkNvidiaNim },
    { name: 'Gemini Fallback', fn: checkGemini },
    { name: 'Tavily Search', fn: checkTavily },
    { name: 'Google Search', fn: checkGoogle },
    { name: 'Alpha Vantage Data', fn: checkAlphaVantage },
    { name: 'Colab Model (Local)', fn: checkColabModel },
  ];

  for (const check of checkList) {
    process.stdout.write(`${check.name.padEnd(25)} ... `);
    const result = await check.fn();

    const icon = {
      OK: '✅',
      WARNING: '⚠️ ',
      FAILED: '❌',
      SKIPPED: '⏭️ ',
    }[result.status];

    console.log(`${icon} ${result.status.padEnd(8)} ${result.message}`);

    if (result.status === 'OK') results.healthy++;
    else if (result.status === 'WARNING') results.warning++;
    else if (result.status === 'FAILED') results.failed++;
  }

  console.log('═'.repeat(50));
  console.log(`\n📊 Summary: ${results.healthy} healthy, ${results.warning} warnings, ${results.failed} failed\n`);

  if (results.failed > 0) {
    console.log('❌ System is NOT healthy. Please fix critical issues.\n');
    process.exit(1);
  } else if (results.warning > 0) {
    console.log('⚠️  System is mostly healthy. Consider reviewing warnings.\n');
    process.exit(0);
  } else {
    console.log('✅ All systems operational!\n');
    process.exit(0);
  }
}

runChecks().catch(err => {
  console.error('Health check error:', err);
  process.exit(1);
});
