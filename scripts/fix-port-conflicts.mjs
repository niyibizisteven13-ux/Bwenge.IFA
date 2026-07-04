#!/usr/bin/env node

/**
 * Fix Port Conflicts - Kills lingering node processes on WebSocket ports
 * 
 * Usage: npm run fix:ports
 * or: node scripts/fix-port-conflicts.mjs
 */

import { execSync } from 'child_process';
import { platform } from 'os';
import { exit } from 'process';

const PORTS_TO_CHECK = [24678, 3000, 5002, 11434, 8000];
const OS = platform();

function killProcessOnPort(port) {
  try {
    if (OS === 'win32') {
      // Windows: taskkill
      const result = execSync(`netstat -ano | findstr :${port}`, { encoding: 'utf8' });
      if (result) {
        const match = result.match(/\s+(\d+)\s*$/m);
        if (match) {
          const pid = match[1];
          console.log(`📌 Found process ${pid} on port ${port}`);
          try {
            execSync(`taskkill /PID ${pid} /F`, { stdio: 'pipe' });
            console.log(`✅ Killed PID ${pid}`);
            return true;
          } catch (e) {
            console.log(`⚠️ Could not kill PID ${pid} (may already be terminated)`);
            return false;
          }
        }
      }
      return false;
    } else {
      // Linux/macOS: lsof
      try {
        const result = execSync(`lsof -i :${port} -t 2>/dev/null || echo ""`, { encoding: 'utf8' });
        if (result.trim()) {
          const pid = result.trim().split('\n')[0];
          console.log(`📌 Found process ${pid} on port ${port}`);
          try {
            execSync(`kill -9 ${pid}`, { stdio: 'pipe' });
            console.log(`✅ Killed PID ${pid}`);
            return true;
          } catch (e) {
            console.log(`⚠️ Could not kill PID ${pid}`);
            return false;
          }
        }
      } catch (e) {
        // lsof might not be available
        console.log(`⚠️ Could not check port ${port} (lsof not available)`);
      }
      return false;
    }
  } catch (e) {
    console.log(`⚠️ Error checking port ${port}: ${e.message}`);
    return false;
  }
}

function main() {
  console.log('\n🔧 IFA Port Conflict Fixer');
  console.log('═══════════════════════════════════\n');

  let killed = 0;
  for (const port of PORTS_TO_CHECK) {
    console.log(`Checking port ${port}...`);
    if (killProcessOnPort(port)) {
      killed++;
    }
  }

  console.log('\n═══════════════════════════════════');
  if (killed > 0) {
    console.log(`✅ Killed ${killed} process(es)\n`);
    console.log('Now try: npm run dev\n');
  } else {
    console.log('✅ No lingering processes found\n');
  }
}

main();
