export type ToolCall = {
  id?: string;
  type?: string;
  function?: {
    name?: string;
    arguments?: string;
  };
};

export type AgentToolHandlers = {
  calculateMath: (query: string) => Promise<unknown>;
  searchLocalKnowledge: (query: string, limit?: number) => Promise<unknown>;
  searchWeb: (query: string) => Promise<unknown>;
  getStockPrice: (symbol: string) => Promise<unknown>;
  getMarketPrices: (symbols?: string[]) => Promise<unknown>;
  getTrainingStatus: () => Promise<unknown>;
  getModelStatus: () => Promise<unknown>;
};

export function buildAgentTools() {
  return [
    {
      type: 'function',
      function: {
        name: 'calculate',
        description: 'Solve arithmetic, algebra, percentages, and finance-style calculations.',
        parameters: {
          type: 'object',
          properties: {
            query: { type: 'string', description: 'The math problem or calculation request.' }
          },
          required: ['query']
        }
      }
    },
    {
      type: 'function',
      function: {
        name: 'search_local_knowledge',
        description: 'Search the local knowledge base and retrieval index for relevant facts.',
        parameters: {
          type: 'object',
          properties: {
            query: { type: 'string', description: 'The search query.' },
            limit: { type: 'number', description: 'How many local hits to retrieve.' }
          },
          required: ['query']
        }
      }
    },
    {
      type: 'function',
      function: {
        name: 'search_web',
        description: 'Search the live web for current information, news, or recent facts.',
        parameters: {
          type: 'object',
          properties: {
            query: { type: 'string', description: 'The live web search query.' }
          },
          required: ['query']
        }
      }
    },
    {
      type: 'function',
      function: {
        name: 'get_stock_price',
        description: 'Get the current price for a stock or market symbol from the local price endpoint.',
        parameters: {
          type: 'object',
          properties: {
            symbol: { type: 'string', description: 'Stock or instrument symbol such as AAPL or BTC.' }
          },
          required: ['symbol']
        }
      }
    },
    {
      type: 'function',
      function: {
        name: 'get_market_prices',
        description: 'Get the current market price snapshot for multiple symbols or the full price map.',
        parameters: {
          type: 'object',
          properties: {
            symbols: {
              type: 'array',
              items: { type: 'string' },
              description: 'Optional list of symbols. Omit to get the full snapshot.'
            }
          }
        }
      }
    },
    {
      type: 'function',
      function: {
        name: 'get_training_status',
        description: 'Check training progress and whether a fine-tuned deployment is active.',
        parameters: {
          type: 'object',
          properties: {}
        }
      }
    },
    {
      type: 'function',
      function: {
        name: 'get_model_status',
        description: 'Check local model availability and status.',
        parameters: {
          type: 'object',
          properties: {}
        }
      }
    }
  ];
}

export async function executeAgentTool(name: string, args: Record<string, unknown>, handlers: AgentToolHandlers) {
  switch (name) {
    case 'calculate':
      return handlers.calculateMath(String(args.query || ''));
    case 'search_local_knowledge':
      return handlers.searchLocalKnowledge(String(args.query || ''), Number(args.limit || 5));
    case 'search_web':
      return handlers.searchWeb(String(args.query || ''));
    case 'get_stock_price':
      return handlers.getStockPrice(String(args.symbol || ''));
    case 'get_market_prices':
      return handlers.getMarketPrices(Array.isArray(args.symbols) ? args.symbols.map(String) : undefined);
    case 'get_training_status':
      return handlers.getTrainingStatus();
    case 'get_model_status':
      return handlers.getModelStatus();
    default:
      return { ok: false, error: `Unknown tool: ${name}` };
  }
}
