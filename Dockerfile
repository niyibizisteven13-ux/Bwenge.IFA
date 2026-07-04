# Multi-stage build for IFA Production
FROM node:18-alpine AS builder

WORKDIR /build

# Copy dependency files
COPY package*.json ./
COPY tsconfig.json ./

# Install dependencies for build
RUN npm ci

# Copy source code
COPY src ./src
COPY public ./public
COPY vite.config.ts ./
COPY server.ts ./

# Build application (Vite + esbuild)
RUN npm run build

# Production runtime image
FROM node:18-alpine

WORKDIR /app

# Install dumb-init for proper signal handling
RUN apk add --no-cache dumb-init

# Create non-root user
RUN addgroup -g 1001 -S nodejs && \
    adduser -S nodejs -u 1001

# Copy package files
COPY package*.json ./

# Install only production dependencies
RUN npm ci --only=production && \
    npm cache clean --force

# Copy built application
COPY --from=builder /build/dist ./dist
COPY --from=builder /build/public ./public

# Copy brain and blueprint data
COPY ifa_brain ./ifa_brain
COPY ifa_blueprint ./ifa_blueprint

# Copy necessary scripts and data (but not private keys)
COPY --chown=nodejs:nodejs scripts/health-check.mjs ./scripts/
COPY --chown=nodejs:nodejs scripts/cleanup-logs.mjs ./scripts/

# Create data and logs directories
RUN mkdir -p data logs && \
    chown -R nodejs:nodejs data logs

# Switch to non-root user
USER nodejs

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD node -e "require('http').get('http://localhost:3000/health', (r) => process.exit(r.statusCode === 200 ? 0 : 1))"

# Expose port
EXPOSE 3000

# Use dumb-init to handle signals properly
ENTRYPOINT ["/sbin/dumb-init", "--"]

# Start application
CMD ["node", "dist/server.cjs"]
