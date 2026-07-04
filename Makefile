.PHONY: help build deploy logs clean health test prod-start prod-stop

help:
	@echo "IFA Production Management Commands"
	@echo "===================================="
	@echo "build          Build Docker image for production"
	@echo "deploy         Deploy with Docker Compose"
	@echo "stop           Stop all containers"
	@echo "logs           Show application logs"
	@echo "health         Run health checks"
	@echo "test           Run all tests"
	@echo "clean          Clean logs and temp files"
	@echo "reset          Full reset (delete containers, volumes)"
	@echo ""

build:
	@echo "🔨 Building Docker image..."
	docker build -t ifa:latest -f Dockerfile .
	@echo "✅ Build complete"

deploy:
	@echo "🚀 Deploying with Docker Compose..."
	docker-compose -f docker-compose.prod.yml up -d
	@echo "✅ Deployment complete"
	@echo "📊 View status: docker-compose -f docker-compose.prod.yml ps"

stop:
	@echo "⏹️  Stopping containers..."
	docker-compose -f docker-compose.prod.yml stop
	@echo "✅ Containers stopped"

start:
	@echo "▶️  Starting containers..."
	docker-compose -f docker-compose.prod.yml start
	@echo "✅ Containers started"

logs:
	@echo "📋 Application logs:"
	docker-compose -f docker-compose.prod.yml logs -f ifa-app

logs-error:
	@echo "❌ Error logs:"
	docker-compose -f docker-compose.prod.yml logs ifa-app | tail -100

health:
	@echo "🏥 Checking system health..."
	npm run health:check

test:
	@echo "🧪 Running tests..."
	npm run test:quality
	npm run test:math-tool
	npm run test:general-knowledge

test-stress:
	@echo "💪 Running stress test..."
	npm run test:stress

clean:
	@echo "🧹 Cleaning logs and temp files..."
	npm run logs:cleanup
	rm -f *.archive.*
	@echo "✅ Cleanup complete"

prod-start: build deploy health
	@echo "✅ Production ready!"

prod-stop: stop clean
	@echo "✅ Production stopped and cleaned"

restart:
	@echo "🔄 Restarting application..."
	docker-compose -f docker-compose.prod.yml restart ifa-app
	sleep 3
	@$(MAKE) health

reset:
	@echo "⚠️  DANGEROUS: Deleting all containers and volumes..."
	@read -p "Continue? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		docker-compose -f docker-compose.prod.yml down -v; \
		echo "✅ Reset complete"; \
	else \
		echo "Cancelled"; \
	fi

backup:
	@echo "💾 Backing up data..."
	docker-compose -f docker-compose.prod.yml exec -T ifa-app mkdir -p /app/backups
	docker-compose -f docker-compose.prod.yml exec -T ifa-app cp /app/ifa_data.json /app/backups/ifa_data.json.$$(date +%s)
	@echo "✅ Backup complete"

shell:
	@echo "🐚 Opening shell in running container..."
	docker-compose -f docker-compose.prod.yml exec ifa-app sh

ps:
	@echo "📦 Container status:"
	@docker-compose -f docker-compose.prod.yml ps

# Development targets
dev:
	npm run dev

dev-esoko:
	npm run dev:esoko

dev-build:
	npm run build

dev-clean:
	npm run clean
	rm -rf dist node_modules

dev-install:
	npm install
	npm run health:check

# Advanced targets
update-deps:
	@echo "📦 Updating dependencies..."
	npm update
	npm audit fix
	npm run lint

security-audit:
	@echo "🔐 Security audit..."
	npm audit
	@echo "Checking for exposed secrets..."
	@grep -r "nvapi-\|AIza\|hf_" dist/ || echo "✅ No secrets in build"

docker-prune:
	@echo "🧹 Pruning unused Docker resources..."
	docker system prune -f

version:
	@echo "Current version: $$(grep version package.json | head -1)"
	@echo "Node version: $$(node --version)"
	@echo "Docker version: $$(docker --version)"
