import test from 'node:test';
import assert from 'node:assert/strict';
import { buildAgentTools, executeAgentTool } from '../src/utils/agentTools.ts';

test('buildAgentTools exposes the expected callable tools', () => {
  const tools = buildAgentTools();
  const names = tools.map(tool => tool.function.name);
  assert.deepEqual(names, [
    'calculate',
    'search_local_knowledge',
    'search_web',
    'get_stock_price',
    'get_market_prices',
    'get_training_status',
    'get_model_status'
  ]);
});

test('executeAgentTool routes calculate calls to the math handler', async () => {
  const result = await executeAgentTool('calculate', { query: '240 divided by 8' }, {
    calculateMath: async (query: string) => ({ ok: true, query, answer: '30' }),
    searchLocalKnowledge: async () => ({ results: [] }),
    searchWeb: async () => ({ results: [], status: 'not_used' }),
    getStockPrice: async () => ({ symbol: 'AAPL', price: 200 }),
    getMarketPrices: async () => ({ prices: { AAPL: 200 } }),
    getTrainingStatus: async () => ({ isTraining: false, progress: 0 }),
    getModelStatus: async () => ({ status: 'ok' })
  });

  const payload = result as { ok: boolean; answer?: string };
  assert.equal(payload.ok, true);
  assert.equal(payload.answer, '30');
});
