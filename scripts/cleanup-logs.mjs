#!/usr/bin/env node
/**
 * Log Cleanup Utility
 * Removes old log files and manages log rotation
 * Run with: npm run logs:cleanup
 */

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.join(__dirname, '..');
const logsDir = path.join(rootDir, 'logs');

const LOG_PATTERNS = [
  'dev-server-*.log',
  'dev-server-*.err.log',
  'server-*.log',
  'server-*.err',
  '*.log',
];

const MAX_LOG_SIZE_MB = 100; // Keep logs under 100MB
const MAX_LOG_AGE_DAYS = 7;   // Delete logs older than 7 days
const MAX_LOG_FILE_AGE_HOURS = 24; // Archive logs older than 24 hours

function getFileSize(filePath) {
  try {
    const stats = fs.statSync(filePath);
    return stats.size / (1024 * 1024); // Convert to MB
  } catch {
    return 0;
  }
}

function getFileAgeHours(filePath) {
  try {
    const stats = fs.statSync(filePath);
    return (Date.now() - stats.mtime.getTime()) / (1000 * 60 * 60);
  } catch {
    return 0;
  }
}

function matchesPattern(filename, patterns) {
  return patterns.some(pattern => {
    const regex = new RegExp('^' + pattern.replace(/\*/g, '.*') + '$');
    return regex.test(filename);
  });
}

function cleanup() {
  console.log('🧹 Starting log cleanup...\n');

  // Clean root directory
  const files = fs.readdirSync(rootDir);
  let removedCount = 0;
  let archivedCount = 0;
  let totalSizeFreed = 0;

  for (const file of files) {
    const filePath = path.join(rootDir, file);
    
    // Skip directories
    if (fs.statSync(filePath).isDirectory()) continue;

    // Check if file matches log patterns
    if (!matchesPattern(file, LOG_PATTERNS)) continue;

    const stats = fs.statSync(filePath);
    const ageHours = getFileAgeHours(filePath);
    const sizeMB = getFileSize(filePath);
    const ageDays = ageHours / 24;

    // Delete very old logs
    if (ageDays > MAX_LOG_AGE_DAYS) {
      try {
        fs.unlinkSync(filePath);
        removedCount++;
        totalSizeFreed += sizeMB;
        console.log(`  ✓ Deleted (${ageDays.toFixed(1)}d old): ${file} (${sizeMB.toFixed(2)}MB)`);
      } catch (err) {
        console.error(`  ✗ Failed to delete ${file}: ${err.message}`);
      }
      continue;
    }

    // Archive old logs (rename with .archive suffix)
    if (ageHours > MAX_LOG_FILE_AGE_HOURS && !file.includes('archive')) {
      const archiveName = file + `.archive.${new Date().toISOString().split('T')[0]}`;
      const archivePath = path.join(rootDir, archiveName);
      try {
        fs.renameSync(filePath, archivePath);
        archivedCount++;
        console.log(`  📦 Archived (${ageHours.toFixed(0)}h old): ${file}`);
      } catch (err) {
        console.error(`  ✗ Failed to archive ${file}: ${err.message}`);
      }
    }
  }

  // Create logs directory if needed
  if (!fs.existsSync(logsDir)) {
    fs.mkdirSync(logsDir, { recursive: true });
    console.log(`  ✓ Created logs directory: ${logsDir}`);
  }

  console.log(`\n📊 Cleanup Summary:`);
  console.log(`  • Files removed: ${removedCount}`);
  console.log(`  • Files archived: ${archivedCount}`);
  console.log(`  • Space freed: ${totalSizeFreed.toFixed(2)}MB`);
  console.log(`  • Logs directory: ${logsDir}`);
  console.log('\n✅ Cleanup complete!\n');
}

try {
  cleanup();
} catch (err) {
  console.error('❌ Cleanup failed:', err.message);
  process.exit(1);
}
