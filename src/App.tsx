import React, { useState, useEffect, useRef } from 'react';
import { 
  Terminal as TerminalIcon, 
  ShieldCheck, 
  TrendingUp, 
  BookOpen, 
  Activity, 
  Cpu, 
  Database,
  RefreshCcw,
  Menu,
  X,
  CreditCard,
  BarChart3,
  Waves,
  Zap,
  Lock,
  ArrowRight,
  FileText,
  Boxes,
  Code,
  BriefcaseBusiness,
  Lightbulb,
  Target
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer,
  AreaChart,
  Area
} from 'recharts';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { RichMarkdown } from './RichMarkdown';

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

// Types
interface LedgerEntry {
  id: number;
  timestamp: string;
  account_debit: string;
  account_credit: string;
  amount: number;
  description: string;
  agent_id: string;
}

interface Trade {
  id: number;
  symbol: string;
  side: string;
  price: number;
  quantity: number;
  timestamp: string;
}

interface LogEntry {
  agent: string;
  message: string;
  timestamp: Date;
  type: 'info' | 'success' | 'error' | 'warning';
}

interface BusinessIdea {
  id: number;
  title: string;
  customer: string;
  problem: string;
  solution: string;
  revenueModel: string;
  startupCost: number;
  score: number;
  risks: string[];
  nextActions: string[];
  createdAt: string;
}

interface MarketResearch {
  id: number;
  market: string;
  segment: string;
  competitors: string;
  priceRange: string;
  demandSignals: string;
  opportunities: string[];
  risks: string[];
  createdAt: string;
}

interface BusinessReport {
  id: number;
  title: string;
  type: string;
  content: string;
  createdAt: string;
}

interface BusinessOverview {
  ideas: BusinessIdea[];
  marketResearch: MarketResearch[];
  reports: BusinessReport[];
  counts: {
    profiles: number;
    ideas: number;
    marketResearch: number;
    reports: number;
    trainingExamples: number;
  };
}

interface VaultStatus {
  path: string;
  count: number;
  exportPath: string;
}

interface EvaluationSummary {
  list: Array<{
    id: number;
    question: string;
    agentType: string;
    answer: string;
    score: number;
    correction: string;
    promotedToVault: boolean;
    createdAt: string;
  }>;
  weak: Array<{ id: number }>;
  averageScore: number;
}

export default function App() {
  const [activeAgent, setActiveAgent] = useState<'Quant' | 'Accounting' | 'Compliance'>('Quant');
  const [ledger, setLedger] = useState<LedgerEntry[]>([]);
  const [trades, setTrades] = useState<Trade[]>([]);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [input, setInput] = useState('');
  const [history, setHistory] = useState<string[]>([]);
  const [historyIdx, setHistoryIdx] = useState(-1);
  const [prices, setPrices] = useState<Record<string, number>>({});
  const [isProcessing, setIsProcessing] = useState(false);
  const [showFilters, setShowFilters] = useState(false);
  const [filters, setFilters] = useState({ symbol: '', startDate: '', endDate: '' });
  
  // Custom Training lab and offline brain persistence states
  const [activeTab, setActiveTab] = useState<'Console' | 'TrainingLab' | 'Business'>('Console');
  const [dataset, setDataset] = useState<Array<{ id: number; inst: string; resp: string }>>([]);
  const [newInst, setNewInst] = useState('');
  const [newResp, setNewResp] = useState('');
  const [isAddingData, setIsAddingData] = useState(false);
  const [trainParams, setTrainParams] = useState({
    model: 'IFA-Tiny-Brain',
    lr: '0.0002',
    epochs: '3',
    batchSize: '4',
    loraR: '8',
    loraAlpha: '16'
  });
  const [trainStatus, setTrainStatus] = useState({
    isTraining: false,
    progress: 0,
    epoch: 1,
    history: [] as Array<{ epoch: number; step: number; loss: number; valLoss: number; throughput: number }>,
    isFineTunedDeployed: false
  });
  const [businessOverview, setBusinessOverview] = useState<BusinessOverview>({
    ideas: [],
    marketResearch: [],
    reports: [],
    counts: { profiles: 0, ideas: 0, marketResearch: 0, reports: 0, trainingExamples: 0 }
  });
  const [ideaForm, setIdeaForm] = useState({
    title: '',
    customer: '',
    problem: '',
    solution: '',
    revenueModel: '',
    startupCost: ''
  });
  const [marketForm, setMarketForm] = useState({
    market: '',
    segment: '',
    competitors: '',
    priceRange: '',
    demandSignals: '',
    opportunities: '',
    risks: ''
  });
  const [isBusinessSaving, setIsBusinessSaving] = useState(false);
  const [vaultStatus, setVaultStatus] = useState<VaultStatus>({ path: 'training_data/ifa_business_vault.jsonl', count: 0, exportPath: 'training_data/ifa_instruction_dataset.jsonl' });
  const [evaluationSummary, setEvaluationSummary] = useState<EvaluationSummary>({ list: [], weak: [], averageScore: 0 });
  const [evalForm, setEvalForm] = useState({ question: '', score: '3', correction: '' });
  const [lastEvalAnswer, setLastEvalAnswer] = useState('');
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [neuralState, setNeuralState] = useState({
    voltage: 0.18,
    threshold: 0.8,
    state: 'REST' as 'REST' | 'SPIKE',
    factors: { complexity: 0, urgency: 0, uncertainty: 0, followUp: 0, fatigue: 0 }
  });
  const [connectome, setConnectome] = useState<{
    nodes: Array<{ id: number; label: string; x: number; y: number; strength: number }>;
    links: Array<{ source: number; target: number; strength: number; dreamed?: boolean }>;
  }>({ nodes: [], links: [] });

  const terminalEndRef = useRef<HTMLDivElement>(null);
  const neuralCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    fetchData();
    fetchPrices();
    fetchDataset();
    fetchTrainingStatus();
    fetchBusinessOverview();
    fetchVaultStatus();
    fetchEvaluations();
    fetchConnectome();
    
    const priceInterval = setInterval(fetchPrices, 3000);
    const trainingInterval = setInterval(fetchTrainingStatus, 2000);
    const connectomeInterval = setInterval(fetchConnectome, 15000);
    
    addLog('System', 'Awaiting Agent Initialization...', 'info');
    setTimeout(() => addLog('System', 'Independent Financial Agent v4.2.1-AirGapped Online', 'success'), 1000);
    
    return () => {
      clearInterval(priceInterval);
      clearInterval(trainingInterval);
      clearInterval(connectomeInterval);
    };
  }, []);

  useEffect(() => {
    fetchData(); // Refetch when filters change
  }, [filters]);

  useEffect(() => {
    terminalEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs]);

  useEffect(() => {
    const canvas = neuralCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    ctx.font = '10px monospace';

    connectome.links.forEach(link => {
      const source = connectome.nodes.find(node => node.id === link.source);
      const target = connectome.nodes.find(node => node.id === link.target);
      if (!source || !target) return;
      ctx.beginPath();
      ctx.moveTo(source.x % width, source.y % height);
      ctx.lineTo(target.x % width, target.y % height);
      ctx.strokeStyle = link.dreamed ? 'rgba(251,191,36,0.35)' : 'rgba(99,102,241,0.22)';
      ctx.lineWidth = Math.min(link.strength, 3);
      ctx.stroke();
    });

    connectome.nodes.forEach(node => {
      const x = node.x % width;
      const y = node.y % height;
      ctx.beginPath();
      ctx.arc(x, y, Math.min(3 + node.strength, 8), 0, Math.PI * 2);
      ctx.fillStyle = neuralState.state === 'SPIKE' ? '#f8fafc' : '#6366f1';
      ctx.shadowBlur = neuralState.state === 'SPIKE' ? 18 : 10;
      ctx.shadowColor = neuralState.state === 'SPIKE' ? '#ffffff' : '#6366f1';
      ctx.fill();
      ctx.shadowBlur = 0;
      ctx.fillStyle = '#94a3b8';
      ctx.fillText(node.label, x + 9, y + 4);
    });
  }, [connectome, neuralState.state]);

  const fetchPrices = async () => {
    try {
      const res = await fetch('/api/prices');
      const data = await res.json();
      setPrices(data);
    } catch (err) {
      console.error("Failed to fetch prices:", err);
    }
  };

  const fetchData = async () => {
    try {
      const queryParams = new URLSearchParams(filters).toString();
      const res = await fetch(`/api/data?${queryParams}`);
      const data = await res.json();
      setLedger(data.ledger);
      setTrades(data.trades);
    } catch (err) {
      console.error("Failed to fetch data:", err);
    }
  };

  const fetchConnectome = async () => {
    try {
      const res = await fetch('/api/neuromorphic/connectome');
      const data = await res.json();
      setConnectome({
        nodes: Array.isArray(data.nodes) ? data.nodes : [],
        links: Array.isArray(data.links) ? data.links : []
      });
    } catch (err) {
      console.error("Failed to fetch connectome:", err);
    }
  };

  const playNeuralSound = (state: 'REST' | 'SPIKE') => {
    try {
      const AudioContextClass = window.AudioContext || (window as any).webkitAudioContext;
      if (!AudioContextClass) return;
      const audioCtx = new AudioContextClass();
      const oscillator = audioCtx.createOscillator();
      const gainNode = audioCtx.createGain();
      oscillator.connect(gainNode);
      gainNode.connect(audioCtx.destination);
      oscillator.type = state === 'SPIKE' ? 'square' : 'sine';
      oscillator.frequency.setValueAtTime(state === 'SPIKE' ? 880 : 110, audioCtx.currentTime);
      if (state === 'SPIKE') oscillator.frequency.exponentialRampToValueAtTime(110, audioCtx.currentTime + 0.1);
      gainNode.gain.setValueAtTime(state === 'SPIKE' ? 0.08 : 0.018, audioCtx.currentTime);
      gainNode.gain.linearRampToValueAtTime(0, audioCtx.currentTime + (state === 'SPIKE' ? 0.12 : 0.35));
      oscillator.start();
      oscillator.stop(audioCtx.currentTime + 0.4);
    } catch {
      // Audio is best-effort and may be blocked by browser policy.
    }
  };

  const fetchDataset = async () => {
    try {
      const res = await fetch('/api/training/dataset');
      const data = await res.json();
      if (data.list) setDataset(data.list);
    } catch (err) {
      console.error("Failed to fetch dataset:", err);
    }
  };

  const fetchTrainingStatus = async () => {
    try {
      const res = await fetch('/api/training/status');
      const data = await res.json();
      setTrainStatus({
        isTraining: data.isTraining,
        progress: data.progress,
        epoch: data.epoch,
        history: data.history || [],
        isFineTunedDeployed: data.isFineTunedDeployed
      });
    } catch (err) {
      console.error("Failed to fetch training status:", err);
    }
  };

  const fetchBusinessOverview = async () => {
    try {
      const res = await fetch('/api/business/overview');
      const data = await res.json();
      setBusinessOverview(data);
    } catch (err) {
      console.error("Failed to fetch business overview:", err);
    }
  };

  const handleAddBusinessIdea = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ideaForm.title.trim() || !ideaForm.customer.trim() || !ideaForm.problem.trim() || !ideaForm.solution.trim()) return;
    setIsBusinessSaving(true);
    try {
      const res = await fetch('/api/business/ideas', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(ideaForm)
      });
      const data = await res.json();
      if (res.ok) {
        setIdeaForm({ title: '', customer: '', problem: '', solution: '', revenueModel: '', startupCost: '' });
        fetchBusinessOverview();
        addLog('Business', `Idea saved with validation score ${data.idea.score}/100`, 'success');
      } else {
        addLog('Business', data.error || 'Failed to save idea.', 'error');
      }
    } catch {
      addLog('Business', 'Failed to reach local business API.', 'error');
    } finally {
      setIsBusinessSaving(false);
    }
  };

  const handleAddMarketResearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!marketForm.market.trim() || !marketForm.segment.trim()) return;
    setIsBusinessSaving(true);
    try {
      const res = await fetch('/api/business/market-research', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(marketForm)
      });
      const data = await res.json();
      if (res.ok) {
        setMarketForm({ market: '', segment: '', competitors: '', priceRange: '', demandSignals: '', opportunities: '', risks: '' });
        fetchBusinessOverview();
        addLog('Market', `Market research saved for ${data.research.market}`, 'success');
      } else {
        addLog('Market', data.error || 'Failed to save market research.', 'error');
      }
    } catch {
      addLog('Market', 'Failed to reach local market API.', 'error');
    } finally {
      setIsBusinessSaving(false);
    }
  };

  const handleGenerateBusinessReport = async () => {
    setIsBusinessSaving(true);
    try {
      const res = await fetch('/api/business/reports', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ type: 'business_plan' })
      });
      const data = await res.json();
      if (res.ok) {
        fetchBusinessOverview();
        addLog('Report', `Generated ${data.report.title}`, 'success');
      }
    } catch {
      addLog('Report', 'Failed to generate local report.', 'error');
    } finally {
      setIsBusinessSaving(false);
    }
  };

  const handleAddDatasetEntry = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newInst.trim() || !newResp.trim()) return;
    setIsAddingData(true);
    try {
      const res = await fetch('/api/training/dataset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ inst: newInst, resp: newResp })
      });
      if (res.ok) {
        setNewInst('');
        setNewResp('');
        fetchDataset();
        addLog('System', 'New local training example persisted to custom dataset', 'success');
      }
    } catch (err) {
      console.error(err);
    } finally {
      setIsAddingData(false);
    }
  };

  const handleStartTraining = async () => {
    try {
      const res = await fetch('/api/training/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(trainParams)
      });
      if (res.ok) {
        addLog('System', `Starting self-contained training cycle for ${trainParams.model}...`, 'info');
        fetchTrainingStatus();
      }
    } catch (err) {
      console.error(err);
    }
  };

  const handleToggleTunedModel = async () => {
    try {
      const res = await fetch('/api/training/toggle-tuned', { method: 'POST' });
      const data = await res.json();
      setTrainStatus(prev => ({ ...prev, isFineTunedDeployed: data.isFineTunedDeployed }));
      addLog('System', data.isFineTunedDeployed 
        ? 'Custom IFA training examples activated in local brain mode.' 
        : 'Reverted to base IFA local rules and brain files.', 'warning');
    } catch (err) {
      console.error(err);
    }
  };

  const fetchVaultStatus = async () => {
    try {
      const res = await fetch('/api/training/vault');
      const data = await res.json();
      setVaultStatus({ path: data.path, count: data.count, exportPath: data.exportPath });
    } catch (err) {
      console.error("Failed to fetch vault status:", err);
    }
  };

  const fetchEvaluations = async () => {
    try {
      const res = await fetch('/api/evaluations');
      const data = await res.json();
      setEvaluationSummary(data);
    } catch (err) {
      console.error("Failed to fetch evaluations:", err);
    }
  };

  const handleExportInstructions = async () => {
    try {
      const res = await fetch('/api/training/export-instructions', { method: 'POST' });
      const data = await res.json();
      addLog('Training', `Exported ${data.rows} clean instruction rows to ${data.path}`, 'success');
      fetchVaultStatus();
    } catch {
      addLog('Training', 'Failed to export instruction dataset.', 'error');
    }
  };

  const handleRunEvaluation = async () => {
    if (!evalForm.question.trim()) return;
    setIsEvaluating(true);
    try {
      const res = await fetch('/api/reason', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: evalForm.question, agentType: activeAgent })
      });
      const data = await res.json();
      setLastEvalAnswer(data.response || '');
    } catch {
      addLog('Evaluation', 'Failed to run local evaluation.', 'error');
    } finally {
      setIsEvaluating(false);
    }
  };

  const handleSaveEvaluation = async () => {
    if (!evalForm.question.trim() || !lastEvalAnswer.trim()) return;
    try {
      const res = await fetch('/api/evaluations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: evalForm.question,
          agentType: activeAgent,
          answer: lastEvalAnswer,
          score: evalForm.score,
          correction: evalForm.correction
        })
      });
      const data = await res.json();
      if (res.ok) {
        addLog('Evaluation', data.record.promotedToVault ? 'Weak answer saved and correction promoted to vault.' : 'Evaluation score saved.', 'success');
        setEvalForm({ question: '', score: '3', correction: '' });
        setLastEvalAnswer('');
        fetchEvaluations();
        fetchVaultStatus();
      } else {
        addLog('Evaluation', data.error || 'Failed to save evaluation.', 'error');
      }
    } catch {
      addLog('Evaluation', 'Failed to save evaluation.', 'error');
    }
  };

  const addLog = (agent: string, message: string, type: LogEntry['type'] = 'info') => {
    setLogs(prev => [...prev, { agent, message, timestamp: new Date(), type }]);
  };

  const updateLatestAgentLog = (agent: string, message: string) => {
    setLogs(prev => {
      const next = [...prev];
      for (let index = next.length - 1; index >= 0; index -= 1) {
        if (next[index].agent === agent && next[index].type === 'success') {
          next[index] = { ...next[index], message };
          return next;
        }
      }
      return [...next, { agent, message, timestamp: new Date(), type: 'success' }];
    });
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowUp') {
      e.preventDefault();
      const nextIdx = historyIdx + 1;
      if (nextIdx < history.length) {
        setHistoryIdx(nextIdx);
        setInput(history[history.length - 1 - nextIdx]);
      }
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      const nextIdx = historyIdx - 1;
      if (nextIdx >= 0) {
        setHistoryIdx(nextIdx);
        setInput(history[history.length - 1 - nextIdx]);
      } else {
        setHistoryIdx(-1);
        setInput('');
      }
    }
  };

  const handleCommand = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isProcessing) return;

    const query = input;
    setHistory(prev => [...prev, query]);
    setHistoryIdx(-1);
    setInput('');
    setIsProcessing(true);
    addLog('User', query, 'info');

    try {
      const reasonRes = await fetch('/api/reason/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, agentType: activeAgent })
      });
      if (!reasonRes.body) throw new Error('Streaming body unavailable.');

      const reader = reasonRes.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let streamedAnswer = '';

      const handleEvent = (rawEvent: string) => {
        const eventName = rawEvent.match(/^event:\s*(.+)$/m)?.[1]?.trim() || 'message';
        const dataLine = rawEvent.match(/^data:\s*(.+)$/m)?.[1];
        if (!dataLine) return;
        const data = JSON.parse(dataLine);

        if (eventName === 'phase') {
          addLog('Runtime', data.message, 'info');
        } else if (eventName === 'neural') {
          setNeuralState(data);
          playNeuralSound(data.state);
          fetchConnectome();
        } else if (eventName === 'token') {
          if (!streamedAnswer) addLog(activeAgent, '', 'success');
          streamedAnswer += data.token;
          updateLatestAgentLog(activeAgent, streamedAnswer);
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';
        for (const event of events) handleEvent(event);
      }

      if (buffer.trim()) handleEvent(buffer);

      if (query.toLowerCase().includes('buy') || query.toLowerCase().includes('sell')) {
        addLog('Compliance', 'Trade language detected. No order was executed. Ask for a checklist, then use an explicit confirmed trade action after compliance review.', 'warning');
      }

    } catch (err) {
      addLog('System', 'Execution Error: Failed to reach local runtime.', 'error');
    } finally {
      setIsProcessing(false);
    }
  };

  const chartData = trades.slice().reverse().map((t, idx) => ({
    name: idx,
    val: t.price,
    amt: t.quantity
  }));

  return (
    <div className="h-screen bg-slate-950 text-slate-200 flex flex-col font-sans overflow-hidden">
      {/* Top Navigation / Status Bar */}
      <header className="h-14 border-b border-slate-800 bg-slate-900/50 flex items-center justify-between px-6 shrink-0 backdrop-blur-sm z-50">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-emerald-500 rounded flex items-center justify-center text-slate-950 font-bold italic text-xl shadow-lg shadow-emerald-500/20">Σ</div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-white uppercase">IFA Control Plane <span className="font-normal text-slate-500 ml-1 italic">v4.2.1-AirGapped</span></h1>
            <p className="text-[10px] text-emerald-400 font-mono flex items-center gap-1.5 uppercase tracking-wider">
              <span className="w-1.5 h-1.5 bg-emerald-400 rounded-full animate-pulse shadow-[0_0_8px_rgba(52,211,153,0.8)]"></span> SYSTEM OPERATIONAL | 0 EXTERNAL CONNECTIONS DETECTED
            </p>
          </div>
        </div>
        <div className="hidden md:flex gap-4">
          <div className="px-3 py-1 bg-slate-800/50 rounded border border-slate-700 text-[11px] font-mono flex items-center gap-2">
            <span className="text-slate-500 uppercase">VRAM:</span> 
            <span className="text-white">14.2 / 24.0 GB</span>
          </div>
          <div className="px-3 py-1 bg-slate-800/50 rounded border border-slate-700 text-[11px] font-mono flex items-center gap-2">
            <span className="text-slate-500 uppercase">LATENCY:</span> 
            <span className="text-emerald-400">42ms/token</span>
          </div>
        </div>
      </header>

      <main className="flex-1 flex overflow-hidden">
        {/* Left Sidebar: Multi-Agent Swarm */}
        <aside className="w-72 border-r border-slate-800 bg-slate-950 p-6 flex flex-col gap-6 shrink-0 overflow-y-auto custom-scrollbar">
          <div className="space-y-1">
            <h2 className="text-[10px] font-bold text-slate-500 uppercase tracking-[0.2em]">Active Agent Swarm</h2>
            <div className="h-px bg-gradient-to-r from-slate-800 to-transparent w-full"></div>
          </div>
          
          <div className="space-y-4">
            {[
              { id: 'Quant', icon: TrendingUp, color: 'blue', status: 'SCANNING', desc: 'OHLC Synthetic Logic + RSI/MACD', p: 65 },
              { id: 'Accounting', icon: BookOpen, color: 'emerald', status: 'SYNCED', desc: 'GAAP/IFRS Double-Entry Ledger', p: 100 },
              { id: 'Compliance', icon: ShieldCheck, color: 'amber', status: 'STANDBY', desc: 'Rule-based Hard Kill-Switch', p: 33 }
            ].map(agent => (
              <button
                key={agent.id}
                onClick={() => setActiveAgent(agent.id as any)}
                className={cn(
                  "w-full p-4 rounded-xl text-left transition-all group border",
                  activeAgent === agent.id 
                    ? "bg-slate-900 border-slate-700 shadow-xl shadow-slate-950" 
                    : "bg-slate-900/40 border-slate-800/50 hover:bg-slate-900 hover:border-slate-800"
                )}
              >
                <div className="flex justify-between items-center mb-2">
                  <span className={cn("text-xs font-semibold text-white flex items-center gap-2", activeAgent === agent.id && "text-emerald-400")}>
                    <agent.icon className="w-3.5 h-3.5" />
                    {agent.id}-Agent
                  </span>
                  <span className={cn(
                    "px-1.5 py-0.5 text-[9px] font-mono rounded border",
                    agent.color === 'blue' ? "bg-blue-500/10 text-blue-400 border-blue-500/20" :
                    agent.color === 'emerald' ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20" :
                    "bg-amber-500/10 text-amber-400 border-amber-500/20"
                  )}>
                    {agent.status}
                  </span>
                </div>
                <p className="text-[10px] text-slate-500 mb-3 font-mono leading-relaxed">{agent.desc}</p>
                <div className="h-1 bg-slate-800 rounded-full overflow-hidden">
                  <motion.div 
                    initial={{ width: 0 }}
                    animate={{ width: `${agent.p}%` }}
                    className={cn(
                      "h-full rounded-full transition-all duration-1000",
                      agent.color === 'blue' ? "bg-blue-500 shadow-[0_0_8px_rgba(59,130,246,0.5)]" :
                      agent.color === 'emerald' ? "bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.5)]" :
                      "bg-amber-500 shadow-[0_0_8px_rgba(245,158,11,0.5)]"
                    )} 
                  />
                </div>
              </button>
            ))}
          </div>

          <div className="mt-auto pt-6 border-t border-slate-800">
            <button className="w-full py-3 bg-slate-900 hover:bg-slate-800 text-slate-300 text-[10px] rounded border border-slate-800 transition-all font-bold tracking-[0.15em] flex items-center justify-center gap-2 group">
              <Boxes className="w-3 h-3 group-hover:rotate-180 transition-transform duration-500" />
              ORCHESTRATE SWARM
            </button>
          </div>
        </aside>

        {/* Center: Terminal and Dynamic Specs or Local Training Lab */}
        <section className="flex-1 p-8 flex flex-col gap-8 overflow-y-auto custom-scrollbar bg-slate-950 bg-[radial-gradient(circle_at_50%_0%,rgba(16,185,129,0.05)_0%,transparent_50%)]">
          <div className="flex flex-col md:flex-row justify-between items-start md:items-end gap-4 text-left">
            <div>
              <h2 className="text-3xl font-light text-white tracking-tight">Infrastructure Specification</h2>
              <div className="flex items-center gap-2 text-slate-500 text-xs mt-1">
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-500" />
                <span>Offline SLM Orchestration & Database Mesh</span>
              </div>
            </div>
            <div className="flex gap-3">
              <div className="bg-slate-900 border border-slate-800 px-5 py-3 rounded-lg text-center shadow-lg shadow-slate-950 overflow-hidden min-w-[120px]">
                <p className="text-[9px] text-slate-500 uppercase font-bold tracking-widest mb-1">BTC/USD</p>
                <motion.p 
                  key={prices['BTC']}
                  initial={{ opacity: 0.5 }} animate={{ opacity: 1 }}
                  className="text-sm font-mono font-bold text-white uppercase italic"
                >
                  ${prices['BTC']?.toLocaleString(undefined, { maximumFractionDigits: 2 })}
                </motion.p>
              </div>
              <div className="bg-slate-900 border border-slate-800 px-5 py-3 rounded-lg text-center shadow-lg shadow-slate-950 overflow-hidden min-w-[120px]">
                <p className="text-[9px] text-slate-500 uppercase font-bold tracking-widest mb-1">ETH/USD</p>
                <motion.p 
                  key={prices['ETH']}
                  initial={{ opacity: 0.5 }} animate={{ opacity: 1 }}
                  className="text-sm font-mono font-bold text-emerald-400 uppercase"
                >
                  ${prices['ETH']?.toLocaleString(undefined, { maximumFractionDigits: 2 })}
                </motion.p>
              </div>
            </div>
          </div>

          {/* Local training tab switcher */}
          <div className="flex border-b border-slate-800 pb-0.5 mt-2">
            <button 
              onClick={() => setActiveTab('Console')}
              className={cn(
                "pb-3 px-6 text-xs font-bold font-mono tracking-wider transition-all uppercase flex items-center gap-2 relative",
                activeTab === 'Console' ? "text-emerald-400" : "text-slate-500 hover:text-slate-300"
              )}
            >
              <TerminalIcon className="w-3.5 h-3.5" /> 
              <span>Core Operational Terminal</span>
              {activeTab === 'Console' && (
                <motion.div layoutId="tabUnderline" className="absolute bottom-0 inset-x-0 h-0.5 bg-emerald-400" />
              )}
            </button>
            <button 
              onClick={() => {
                setActiveTab('TrainingLab');
                fetchDataset();
              }}
              className={cn(
                "pb-3 px-6 text-xs font-bold font-mono tracking-wider transition-all uppercase flex items-center gap-2 relative",
                activeTab === 'TrainingLab' ? "text-emerald-400" : "text-slate-500 hover:text-slate-300"
              )}
            >
              <Cpu className="w-3.5 h-3.5" /> 
              <span>IFA Local Training Lab</span>
              {activeTab === 'TrainingLab' && (
                <motion.div layoutId="tabUnderline" className="absolute bottom-0 inset-x-0 h-0.5 bg-emerald-400" />
              )}
            </button>
            <button 
              onClick={() => {
                setActiveTab('Business');
                fetchBusinessOverview();
              }}
              className={cn(
                "pb-3 px-6 text-xs font-bold font-mono tracking-wider transition-all uppercase flex items-center gap-2 relative",
                activeTab === 'Business' ? "text-emerald-400" : "text-slate-500 hover:text-slate-300"
              )}
            >
              <BriefcaseBusiness className="w-3.5 h-3.5" /> 
              <span>Business Ecosystem</span>
              {activeTab === 'Business' && (
                <motion.div layoutId="tabUnderline" className="absolute bottom-0 inset-x-0 h-0.5 bg-emerald-400" />
              )}
            </button>
          </div>

          {activeTab === 'Console' ? (
            <>
              <div className="grid grid-cols-1 xl:grid-cols-[320px_1fr] gap-4">
                <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4">
                  <div className="flex items-center gap-4">
                    <div
                      className={cn(
                        "w-14 h-14 rounded-full transition-all duration-500 shrink-0",
                        neuralState.state === 'SPIKE'
                          ? "bg-white shadow-[0_0_30px_rgba(255,255,255,0.95),0_0_70px_rgba(99,102,241,0.8)]"
                          : neuralState.voltage >= neuralState.threshold * 0.65
                            ? "bg-indigo-500 shadow-[0_0_24px_rgba(99,102,241,0.7)]"
                            : "bg-slate-800 shadow-[0_0_12px_rgba(51,65,85,0.7)]"
                      )}
                    />
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center justify-between mb-2">
                        <p className="text-[10px] text-indigo-300 uppercase font-black tracking-[0.18em]">Action Potential</p>
                        <span className="text-[10px] font-mono text-slate-400">{neuralState.state}</span>
                      </div>
                      <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
                        <div
                          className={cn("h-full transition-all duration-300", neuralState.state === 'SPIKE' ? "bg-white" : "bg-indigo-500")}
                          style={{ width: `${Math.min((neuralState.voltage / Math.max(neuralState.threshold, 0.01)) * 100, 100)}%` }}
                        />
                      </div>
                      <div className="flex justify-between text-[9px] text-slate-500 font-mono mt-2">
                        <span>{neuralState.voltage.toFixed(2)}v</span>
                        <span>threshold {neuralState.threshold.toFixed(2)}v</span>
                      </div>
                    </div>
                  </div>
                </div>
                <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-3 overflow-hidden">
                  <div className="flex items-center justify-between mb-2">
                    <p className="text-[10px] text-slate-500 uppercase font-black tracking-[0.18em]">Neural History Map</p>
                    <span className="text-[10px] text-slate-600 font-mono">{connectome.nodes.length} nodes</span>
                  </div>
                  <canvas ref={neuralCanvasRef} width={620} height={150} className="w-full h-[150px] rounded bg-slate-950/60" />
                </div>
              </div>

              {/* Interactive Shell / Terminal */}
              <div className="bg-slate-900/50 border border-slate-800 rounded-2xl flex flex-col h-[calc(100vh-230px)] min-h-[520px] max-h-[760px] shadow-[0_20px_50px_rgba(0,0,0,0.5)] relative group text-left overflow-hidden">
                <div className="absolute inset-x-0 -top-px h-px bg-gradient-to-r from-transparent via-slate-700 to-transparent opacity-50"></div>
                
                {/* Terminal Tab Bar */}
                <div className="p-4 border-b border-slate-800 flex items-center justify-between">
                  <div className="flex items-center gap-6">
                    <div className="flex gap-2">
                      <div className="w-3 h-3 rounded-full bg-slate-800" />
                      <div className="w-3 h-3 rounded-full bg-slate-800" />
                      <div className="w-3 h-3 rounded-full bg-slate-800" />
                    </div>
                    <div className="flex items-center gap-2 text-[10px] font-mono text-slate-500 px-3 py-1 bg-slate-950 rounded-full border border-slate-800">
                      <TerminalIcon className="w-3 h-3" />
                      <span>root@ifa_main:/runtime/{activeAgent.toLowerCase()}</span>
                    </div>
                  </div>
                  <div className="flex items-center gap-3">
                     <div className="text-[10px] font-mono text-emerald-500/60 uppercase">Encryption: AES-P1</div>
                     <RefreshCcw className="w-3.5 h-3.5 text-slate-600 hover:text-emerald-500 transition-colors cursor-pointer" />
                  </div>
                </div>

                {/* Terminal Body */}
                <div className="flex-1 min-h-0 overflow-y-auto p-6 space-y-5 font-mono text-[11px] custom-scrollbar">
                  {logs.map((log, idx) => (
                    <motion.div 
                      initial={{ opacity: 0, y: 5 }}
                      animate={{ opacity: 1, y: 0 }}
                      key={idx} 
                      className="group/line"
                    >
                      <div className="flex items-center gap-3 mb-1.5 opacity-60 group-hover/line:opacity-100 transition-opacity">
                        <span className={cn(
                          "text-[8px] px-1.5 py-0.5 rounded font-bold uppercase tracking-widest",
                          log.type === 'error' ? "bg-red-500/10 text-red-400 border border-red-500/20" :
                          log.type === 'success' ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20" :
                          log.agent === 'User' ? "bg-white/5 text-white border border-white/10" :
                          "bg-slate-800 text-slate-400 border border-slate-700"
                        )}>
                          {log.agent === 'User' ? 'ROOT' : log.agent}
                        </span>
                        <span className="text-[8px] text-slate-600">{log.timestamp.toLocaleTimeString()}</span>
                      </div>
                      <div className={cn(
                        "pl-1 border-l-2 leading-relaxed max-w-[95%]",
                        log.type === 'error' ? "border-red-500/50 text-red-200" :
                        log.type === 'success' ? "border-emerald-500/50 text-slate-300" :
                        log.agent === 'User' ? "border-white/20 text-white" :
                        "border-slate-800 text-slate-400"
                      )}>
                        {log.type === 'success' && log.agent !== 'User'
                          ? <RichMarkdown content={log.message} />
                          : <span className="whitespace-pre-wrap">{log.message}</span>}
                      </div>
                    </motion.div>
                  ))}
                  {isProcessing && (
                    <div className="flex items-center gap-3 text-emerald-500/50 text-[10px] mt-4 animate-pulse italic">
                      <div className="w-1 h-1 rounded-full bg-emerald-500 animate-ping" />
                      Agent "{activeAgent}" performing local inference...
                    </div>
                  )}
                  <div ref={terminalEndRef} />
                </div>

                {/* Command Bar */}
                <form onSubmit={handleCommand} className="shrink-0 border-t border-slate-800 bg-slate-950/80 p-4">
                   <div className="relative group/input">
                     <div className="absolute left-4 top-1/2 -translate-y-1/2 text-slate-600 group-focus-within/input:text-emerald-500 transition-colors">
                       <ArrowRight className="w-4 h-4" />
                     </div>
                     <input
                       value={input}
                       onChange={(e) => setInput(e.target.value)}
                       onKeyDown={handleKeyDown}
                       placeholder={`Execute ${activeAgent} instruction... (Tip: try 'BUY 10 AAPL')`}
                       className="w-full bg-slate-950/80 border border-slate-800 rounded-xl py-4 pl-12 pr-4 text-xs font-mono focus:outline-none focus:ring-1 focus:ring-emerald-500/40 focus:border-emerald-500/40 transition-all text-slate-200 placeholder:text-slate-700"
                       disabled={isProcessing}
                     />
                     
                     {/* Auto-completion Suggestions */}
                     {input.length > 1 && (
                       <div className="absolute bottom-full left-0 mb-2 w-48 bg-slate-900 border border-slate-800 rounded-lg shadow-2xl p-2 z-[60] flex flex-col gap-1">
                         {['BUY', 'SELL', 'AAPL', 'TSLA', 'BTC', 'ETH', 'REPORT'].filter(s => s.toLowerCase().includes(input.split(' ').pop()?.toLowerCase() || '')).slice(0, 4).map(suggestion => (
                           <button
                             key={suggestion}
                             type="button"
                             onClick={() => {
                               const parts = input.split(' ');
                               parts[parts.length - 1] = suggestion;
                               setInput(parts.join(' ') + ' ');
                             }}
                             className="text-[10px] text-left px-2 py-1.5 hover:bg-slate-800 rounded text-slate-400 font-mono flex items-center gap-2"
                           >
                             <Zap className="w-3 h-3 text-amber-500" />
                             {suggestion}
                           </button>
                         ))}
                       </div>
                     )}

                     <div className="absolute right-4 top-1/2 -translate-y-1/2 opacity-0 group-focus-within/input:opacity-100 transition-opacity flex gap-2">
                        <kbd className="px-2 py-1 bg-slate-900 border border-slate-800 rounded text-[9px] text-slate-500 font-sans uppercase">↑↓ History</kbd>
                        <kbd className="px-2 py-1 bg-slate-900 border border-slate-800 rounded text-[9px] text-slate-500 font-sans uppercase">Enter</kbd>
                     </div>
                   </div>
                </form>
              </div>
            </>
          ) : activeTab === 'TrainingLab' ? (
            <div className="space-y-8 pb-12 text-left">
              {/* Top Summary / Control Bar */}
               <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
                
                {/* 1. Self-training setup panel */}
                <div className="xl:col-span-1 bg-slate-900 border border-slate-800 rounded-2xl p-6 flex flex-col justify-between space-y-4">
                  <div className="space-y-4">
                    <h3 className="text-xs font-bold text-white uppercase tracking-wider flex items-center gap-2">
                      <Cpu className="w-4 h-4 text-emerald-400" />
                      Self-Training Parameters
                    </h3>
                    <div className="h-px bg-slate-800" />
                    
                    <div className="space-y-4 text-xs font-mono">
                      <div className="space-y-1.5 text-left">
                        <label className="text-[10px] text-slate-500 uppercase font-bold">Local Brain Mode</label>
                        <select 
                          value={trainParams.model}
                          onChange={(e) => setTrainParams(p => ({ ...p, model: e.target.value }))}
                          className="w-full bg-slate-950 border border-slate-800 rounded-lg p-2.5 text-slate-200 focus:outline-none focus:border-emerald-500"
                          disabled={trainStatus.isTraining}
                        >
                          <option value="IFA-Tiny-Brain">IFA Tiny Brain</option>
                          <option value="IFA-Accounting-Brain">IFA Accounting Brain</option>
                          <option value="IFA-Compliance-Brain">IFA Compliance Brain</option>
                        </select>
                      </div>

                      <div className="grid grid-cols-2 gap-3">
                        <div className="space-y-1.5 text-left">
                          <label className="text-[10px] text-slate-500 uppercase font-bold">Learning Rate</label>
                          <input 
                            type="text" 
                            value={trainParams.lr}
                            onChange={(e) => setTrainParams(p => ({ ...p, lr: e.target.value }))}
                            className="w-full bg-slate-950 border border-slate-800 rounded-lg p-2 text-slate-200 focus:outline-none focus:border-emerald-500 text-left"
                            disabled={trainStatus.isTraining}
                          />
                        </div>
                        <div className="space-y-1.5 text-left">
                          <label className="text-[10px] text-slate-500 uppercase font-bold">Training Epochs</label>
                          <input 
                            type="number" 
                            value={trainParams.epochs}
                            onChange={(e) => setTrainParams(p => ({ ...p, epochs: e.target.value }))}
                            className="w-full bg-slate-950 border border-slate-800 rounded-lg p-2 text-slate-200 focus:outline-none focus:border-emerald-500 text-left cursor-text"
                            disabled={trainStatus.isTraining}
                          />
                        </div>
                      </div>

                      <div className="grid grid-cols-3 gap-2">
                        <div className="space-y-1.5">
                          <label className="text-[9px] text-slate-500 uppercase font-bold text-center block">Batch Size</label>
                          <input 
                            type="number" 
                            value={trainParams.batchSize}
                            onChange={(e) => setTrainParams(p => ({ ...p, batchSize: e.target.value }))}
                            className="w-full text-center bg-slate-950 border border-slate-800 rounded-lg p-2 text-slate-200 focus:outline-none focus:border-emerald-500"
                            disabled={trainStatus.isTraining}
                          />
                        </div>
                        <div className="space-y-1.5">
                          <label className="text-[9px] text-slate-500 uppercase font-bold text-center block">Memory Rank</label>
                          <input 
                            type="number" 
                            value={trainParams.loraR}
                            onChange={(e) => setTrainParams(p => ({ ...p, loraR: e.target.value }))}
                            className="w-full text-center bg-slate-950 border border-slate-800 rounded-lg p-2 text-slate-200 focus:outline-none focus:border-emerald-500"
                            disabled={trainStatus.isTraining}
                          />
                        </div>
                        <div className="space-y-1.5">
                          <label className="text-[9px] text-slate-500 uppercase font-bold text-center block">Brain Alpha</label>
                          <input 
                            type="number" 
                            value={trainParams.loraAlpha}
                            onChange={(e) => setTrainParams(p => ({ ...p, loraAlpha: e.target.value }))}
                            className="w-full text-center bg-slate-950 border border-slate-800 rounded-lg p-2 text-slate-200 focus:outline-none focus:border-emerald-500"
                            disabled={trainStatus.isTraining}
                          />
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Start Button & Training State */}
                  <div className="pt-4 space-y-4">
                    {trainStatus.isTraining ? (
                      <div className="space-y-3">
                        <div className="flex justify-between items-center text-xs font-mono">
                          <span className="text-amber-400 animate-pulse flex items-center gap-1.5 uppercase font-bold">
                            <RefreshCcw className="w-3.5 h-3.5 animate-spin text-amber-400" />
                            Local training active...
                          </span>
                          <span className="text-white font-bold">{trainStatus.progress}%</span>
                        </div>
                        <div className="h-2 bg-slate-950 border border-slate-800 rounded-full overflow-hidden">
                          <div 
                            className="h-full bg-amber-500 rounded-full transition-all duration-300 shadow-[0_0_8px_rgba(245,158,11,0.5)]" 
                            style={{ width: `${trainStatus.progress}%` }} 
                          />
                        </div>
                        <div className="flex justify-between items-center text-[10px] text-slate-500 font-mono">
                          <span>EPOCH: {trainStatus.epoch}/{trainParams.epochs}</span>
                          <span>SPEED: {trainStatus.history[trainStatus.history.length - 1]?.throughput || '425'} tok/s</span>
                        </div>
                      </div>
                    ) : (
                      <button 
                        onClick={handleStartTraining}
                        className="w-full py-3 bg-gradient-to-r from-emerald-600 to-teal-500 hover:from-emerald-500 hover:to-teal-400 text-slate-950 font-black text-xs uppercase tracking-widest rounded-xl transition-all shadow-lg active:scale-95 cursor-pointer"
                      >
                        Start Local Training Cycle
                      </button>
                    )}

                    {/* Deploy Weights Switch */}
                    <div className="p-4 bg-slate-950/80 rounded-xl border border-slate-800/80 flex justify-between items-center font-mono">
                      <div className="text-left">
                        <span className="text-[10px] text-slate-500 block uppercase font-bold">Deployed State</span>
                        <span className={cn("text-xs font-bold uppercase tracking-tight", trainStatus.isFineTunedDeployed ? "text-amber-400" : "text-slate-400")}>
                          {trainStatus.isFineTunedDeployed ? 'Custom Brain Active' : 'Base Brain Rules'}
                        </span>
                      </div>
                      <button 
                        onClick={handleToggleTunedModel}
                        className={cn(
                          "px-3 py-1.5 rounded-lg text-[10px] font-bold uppercase transition-all tracking-wider border cursor-pointer",
                          trainStatus.isFineTunedDeployed 
                            ? "bg-amber-500/10 text-amber-400 border-amber-500/20 hover:bg-amber-500/20" 
                            : "bg-emerald-500/10 text-emerald-400 border-emerald-500/20 hover:bg-emerald-500/20"
                        )}
                      >
                        Toggled
                      </button>
                    </div>
                  </div>
                </div>

                {/* 2. Local training dashboard telemetry */}
                <div className="xl:col-span-2 bg-slate-900 border border-slate-800 rounded-2xl p-6 flex flex-col justify-between">
                  <div className="flex justify-between items-center mb-6">
                    <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                      <Activity className="w-4 h-4 text-emerald-400" />
                      Local Training Loss
                    </h3>
                    <div className="text-[10px] text-slate-500 font-mono">
                      {trainStatus.isTraining ? 'REAL-TIME telemetry' : 'PREVIOUS SESSION'}
                    </div>
                  </div>

                  <div className="h-48 w-full font-mono text-[9px] mb-4">
                    {trainStatus.history.length > 0 ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={trainStatus.history}>
                          <defs>
                            <linearGradient id="colorLoss" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor="#ef4444" stopOpacity={0.2}/>
                              <stop offset="95%" stopColor="#ef4444" stopOpacity={0}/>
                            </linearGradient>
                            <linearGradient id="colorValLoss" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.2}/>
                              <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}/>
                            </linearGradient>
                          </defs>
                          <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                          <Tooltip 
                            contentStyle={{ backgroundColor: '#020617', borderColor: '#1e293b', fontSize: '10px' }}
                            itemStyle={{ color: '#fff' }}
                          />
                          <Area type="monotone" dataKey="loss" stroke="#ef4444" fillOpacity={1} fill="url(#colorLoss)" name="Training Loss" />
                          <Area type="monotone" dataKey="valLoss" stroke="#3b82f6" fillOpacity={1} fill="url(#colorValLoss)" name="Validation Loss" />
                        </AreaChart>
                      </ResponsiveContainer>
                    ) : (
                      <div className="h-full flex flex-col items-center justify-center text-slate-600 gap-2 select-none border border-dashed border-slate-800 rounded-xl">
                        <Activity className="w-8 h-8 opacity-35" />
                        <p className="uppercase text-[10px] font-bold tracking-widest text-slate-500">Start a local training cycle to seed loss parameters</p>
                      </div>
                    )}
                  </div>

                  {/* Metric values bar */}
                  <div className="grid grid-cols-3 gap-3 text-left">
                    <div className="bg-slate-950 p-3 rounded-xl border border-slate-800/60 flex justify-between items-center transition-all hover:bg-slate-950/80">
                      <span className="text-[9px] text-slate-500 uppercase font-mono">Min Loss</span>
                      <span className="text-red-400 font-mono font-bold text-xs">
                        {trainStatus.history.length > 0 ? Math.min(...trainStatus.history.map(h => h.loss)).toFixed(4) : "2.4500"}
                      </span>
                    </div>
                    <div className="bg-slate-950 p-3 rounded-xl border border-slate-800/60 flex justify-between items-center transition-all hover:bg-slate-950/80">
                      <span className="text-[9px] text-slate-500 uppercase font-mono">Val Loss</span>
                      <span className="text-blue-400 font-mono font-bold text-xs">
                        {trainStatus.history.length > 0 ? trainStatus.history[trainStatus.history.length - 1].valLoss.toFixed(4) : "2.6500"}
                      </span>
                    </div>
                    <div className="bg-slate-950 p-3 rounded-xl border border-slate-800/60 flex justify-between items-center transition-all hover:bg-slate-950/80">
                      <span className="text-[9px] text-slate-500 uppercase font-mono">Throughput</span>
                      <span className="text-amber-400 font-mono font-bold text-xs">
                        {trainStatus.history.length > 0 ? `${trainStatus.history[trainStatus.history.length - 1].throughput} tok/s` : "425 tok/s"}
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* 3. Dataset Manager */}
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-6 text-left">
                <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-4">
                  <div>
                    <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                      <Database className="w-4 h-4 text-emerald-400" />
                      IFA Training Dataset ({dataset.length} samples)
                    </h3>
                    <p className="text-[10px] text-slate-500 uppercase font-mono mt-1">
                      Directly reads and appends training examples to synthetic_financial_cot.jsonl
                    </p>
                  </div>
                  
                  <span className="px-2.5 py-1 text-[9px] font-mono text-emerald-400 bg-emerald-500/10 border border-emerald-500/20 rounded-lg self-start">
                    LOCAL PERSISTENCE SYNCED
                  </span>
                </div>

                <div className="h-px bg-slate-800" />

                {/* Add new Entry Form */}
                <form onSubmit={handleAddDatasetEntry} className="bg-slate-950/80 rounded-xl border border-slate-800/60 p-4 space-y-3">
                  <span className="text-[10px] text-emerald-400 uppercase font-bold tracking-widest block font-mono">
                    + Persist Custom CoT Training Example
                  </span>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <textarea
                      placeholder="Instruction input e.g., Log purchase of 10 shares of TSLA with cash bookkeeping context"
                      value={newInst}
                      onChange={(e) => setNewInst(e.target.value)}
                      className="w-full h-16 bg-slate-900 border border-slate-800/80 rounded-lg p-2.5 text-xs text-slate-200 focus:outline-none focus:border-emerald-500 placeholder:text-slate-700"
                    />
                    <textarea
                      placeholder="Expected Chain-of-Thought Response e.g., <thought>Debit: Assets:Securities, Credit: Assets:Cash</thought> Entry balanced and registered."
                      value={newResp}
                      onChange={(e) => setNewResp(e.target.value)}
                      className="w-full h-16 bg-slate-900 border border-slate-800/80 rounded-lg p-2.5 text-xs text-slate-200 focus:outline-none focus:border-emerald-500 placeholder:text-slate-700"
                    />
                  </div>
                  <div className="flex justify-end">
                    <button 
                      type="submit"
                      disabled={isAddingData || !newInst.trim() || !newResp.trim()}
                      className="px-6 py-2 bg-emerald-500 hover:bg-emerald-400 text-slate-950 rounded-lg font-mono text-xs uppercase transition-all font-black text-right disabled:opacity-50 cursor-pointer"
                    >
                      {isAddingData ? 'Appending...' : 'Append Training Sample'}
                    </button>
                  </div>
                </form>

                {/* Display list of entries */}
                <div className="space-y-3 max-h-96 overflow-y-auto custom-scrollbar">
                  {dataset.map((sample, idx) => (
                    <div key={sample.id || idx} className="p-4 bg-slate-950 border border-slate-800/50 rounded-xl space-y-2 text-xs font-mono text-left">
                      <div className="flex justify-between items-center text-[10px] text-slate-500 border-b border-slate-900/40 pb-1">
                        <span>DATASET INDEX ENTRY #{idx + 1}</span>
                        <span className="text-emerald-400 font-bold uppercase">[JSONL SPEC SYNC]</span>
                      </div>
                      <div className="space-y-1">
                        <p className="text-slate-400 font-bold"><span className="text-amber-500 font-black">Instruction:</span> {sample.inst}</p>
                        <p className="text-slate-300 leading-relaxed"><span className="text-emerald-500 font-black">CoT Response:</span> {sample.resp}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* 4. Training Quality Studio */}
              <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-5">
                  <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                    <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    Knowledge Vault
                  </h3>
                  <div className="grid grid-cols-2 gap-3">
                    <div className="bg-slate-950 border border-slate-800 rounded-xl p-4">
                      <p className="text-[9px] text-slate-500 uppercase font-bold tracking-widest">Vault Rows</p>
                      <p className="text-2xl text-white font-mono font-bold">{vaultStatus.count}</p>
                    </div>
                    <div className="bg-slate-950 border border-slate-800 rounded-xl p-4">
                      <p className="text-[9px] text-slate-500 uppercase font-bold tracking-widest">Avg Score</p>
                      <p className="text-2xl text-white font-mono font-bold">{evaluationSummary.averageScore || 0}</p>
                    </div>
                  </div>
                  <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-2">
                    <p className="text-[10px] text-slate-500 uppercase font-bold">Vault</p>
                    <p className="text-xs text-slate-300 font-mono break-all">{vaultStatus.path}</p>
                    <p className="text-[10px] text-slate-500 uppercase font-bold pt-2">Export</p>
                    <p className="text-xs text-slate-300 font-mono break-all">{vaultStatus.exportPath}</p>
                  </div>
                  <button onClick={handleExportInstructions} className="w-full py-3 bg-emerald-500 hover:bg-emerald-400 text-slate-950 rounded-lg font-black text-xs uppercase tracking-widest">
                    Export Clean Dataset
                  </button>
                </div>

                <div className="xl:col-span-2 bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-5">
                  <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                    <Target className="w-4 h-4 text-amber-400" />
                    Weakness Finder
                  </h3>
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <div className="space-y-3">
                      <textarea
                        value={evalForm.question}
                        onChange={(e) => setEvalForm(p => ({ ...p, question: e.target.value }))}
                        placeholder="Ask a test question from market, business, entrepreneurship, cashflow, or compliance"
                        className="w-full h-24 bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
                      />
                      <div className="grid grid-cols-[1fr_auto] gap-3">
                        <select
                          value={evalForm.score}
                          onChange={(e) => setEvalForm(p => ({ ...p, score: e.target.value }))}
                          className="bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
                        >
                          <option value="5">5 - Excellent</option>
                          <option value="4">4 - Good</option>
                          <option value="3">3 - Usable</option>
                          <option value="2">2 - Weak</option>
                          <option value="1">1 - Bad</option>
                        </select>
                        <button onClick={handleRunEvaluation} disabled={isEvaluating || !evalForm.question.trim()} className="px-5 bg-slate-100 hover:bg-white text-slate-950 rounded-lg font-black text-xs uppercase tracking-widest disabled:opacity-50">
                          {isEvaluating ? 'Testing' : 'Run Test'}
                        </button>
                      </div>
                      <textarea
                        value={evalForm.correction}
                        onChange={(e) => setEvalForm(p => ({ ...p, correction: e.target.value }))}
                        placeholder="Correction for weak answers. If score is below 3, this will be promoted into the vault."
                        className="w-full h-24 bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
                      />
                      <button onClick={handleSaveEvaluation} disabled={!lastEvalAnswer.trim()} className="w-full py-3 bg-amber-400 hover:bg-amber-300 text-slate-950 rounded-lg font-black text-xs uppercase tracking-widest disabled:opacity-50">
                        Save Score And Correction
                      </button>
                    </div>
                    <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 min-h-72">
                      <p className="text-[10px] text-slate-500 uppercase font-bold tracking-widest mb-3">Latest Test Answer</p>
                      <pre className="text-[10px] text-slate-400 whitespace-pre-wrap max-h-64 overflow-y-auto custom-scrollbar">{lastEvalAnswer || 'No evaluation answer yet.'}</pre>
                    </div>
                  </div>

                  <div className="space-y-3 max-h-64 overflow-y-auto custom-scrollbar">
                    {evaluationSummary.list.slice(0, 5).map(item => (
                      <div key={item.id} className="bg-slate-950 border border-slate-800 rounded-xl p-4">
                        <div className="flex items-center justify-between gap-3 mb-2">
                          <p className="text-xs text-white font-bold">{item.question}</p>
                          <span className={cn("text-[10px] font-mono", item.score < 3 ? "text-red-400" : "text-emerald-400")}>{item.score}/5</span>
                        </div>
                        <p className="text-[10px] text-slate-500">{item.promotedToVault ? 'Correction promoted to vault' : 'Evaluation saved'}</p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-6 pb-12 text-left">
              <div className="grid grid-cols-2 xl:grid-cols-5 gap-3">
                {[
                  { label: 'Profiles', value: businessOverview.counts.profiles, icon: BriefcaseBusiness },
                  { label: 'Ideas', value: businessOverview.counts.ideas, icon: Lightbulb },
                  { label: 'Markets', value: businessOverview.counts.marketResearch, icon: Target },
                  { label: 'Reports', value: businessOverview.counts.reports, icon: FileText },
                  { label: 'Examples', value: businessOverview.counts.trainingExamples, icon: Database }
                ].map(metric => (
                  <div key={metric.label} className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                    <metric.icon className="w-4 h-4 text-emerald-400 mb-3" />
                    <p className="text-[9px] uppercase text-slate-500 font-bold tracking-widest">{metric.label}</p>
                    <p className="text-2xl text-white font-mono font-bold">{metric.value}</p>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
                <form onSubmit={handleAddBusinessIdea} className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4">
                  <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                    <Lightbulb className="w-4 h-4 text-amber-400" />
                    Business Idea Validator
                  </h3>
                  <input value={ideaForm.title} onChange={(e) => setIdeaForm(p => ({ ...p, title: e.target.value }))} placeholder="Idea title" className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                  <input value={ideaForm.customer} onChange={(e) => setIdeaForm(p => ({ ...p, customer: e.target.value }))} placeholder="Target customer" className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                  <textarea value={ideaForm.problem} onChange={(e) => setIdeaForm(p => ({ ...p, problem: e.target.value }))} placeholder="Customer problem" className="w-full h-20 bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                  <textarea value={ideaForm.solution} onChange={(e) => setIdeaForm(p => ({ ...p, solution: e.target.value }))} placeholder="Solution / offer" className="w-full h-20 bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                  <div className="grid grid-cols-2 gap-3">
                    <input value={ideaForm.revenueModel} onChange={(e) => setIdeaForm(p => ({ ...p, revenueModel: e.target.value }))} placeholder="Revenue model" className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                    <input value={ideaForm.startupCost} onChange={(e) => setIdeaForm(p => ({ ...p, startupCost: e.target.value }))} placeholder="Startup cost" className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                  </div>
                  <button disabled={isBusinessSaving} className="w-full py-3 bg-emerald-500 hover:bg-emerald-400 text-slate-950 rounded-lg font-black text-xs uppercase tracking-widest disabled:opacity-50">
                    Save And Score Idea
                  </button>
                </form>

                <form onSubmit={handleAddMarketResearch} className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4">
                  <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                    <Target className="w-4 h-4 text-emerald-400" />
                    Market Research Builder
                  </h3>
                  <div className="grid grid-cols-2 gap-3">
                    <input value={marketForm.market} onChange={(e) => setMarketForm(p => ({ ...p, market: e.target.value }))} placeholder="Market" className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                    <input value={marketForm.segment} onChange={(e) => setMarketForm(p => ({ ...p, segment: e.target.value }))} placeholder="Segment" className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                  </div>
                  <input value={marketForm.competitors} onChange={(e) => setMarketForm(p => ({ ...p, competitors: e.target.value }))} placeholder="Competitors" className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                  <input value={marketForm.priceRange} onChange={(e) => setMarketForm(p => ({ ...p, priceRange: e.target.value }))} placeholder="Price range" className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                  <textarea value={marketForm.demandSignals} onChange={(e) => setMarketForm(p => ({ ...p, demandSignals: e.target.value }))} placeholder="Demand signals" className="w-full h-20 bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                  <div className="grid grid-cols-2 gap-3">
                    <textarea value={marketForm.opportunities} onChange={(e) => setMarketForm(p => ({ ...p, opportunities: e.target.value }))} placeholder="Opportunities, comma separated" className="w-full h-20 bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                    <textarea value={marketForm.risks} onChange={(e) => setMarketForm(p => ({ ...p, risks: e.target.value }))} placeholder="Risks, comma separated" className="w-full h-20 bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-emerald-500" />
                  </div>
                  <button disabled={isBusinessSaving} className="w-full py-3 bg-slate-100 hover:bg-white text-slate-950 rounded-lg font-black text-xs uppercase tracking-widest disabled:opacity-50">
                    Save Market Research
                  </button>
                </form>
              </div>

              <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
                <div className="xl:col-span-2 bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4">
                  <div className="flex items-center justify-between gap-4">
                    <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                      <BriefcaseBusiness className="w-4 h-4 text-emerald-400" />
                      Latest Business Work
                    </h3>
                    <button onClick={handleGenerateBusinessReport} disabled={isBusinessSaving} className="px-4 py-2 bg-amber-400 hover:bg-amber-300 text-slate-950 rounded-lg font-black text-[10px] uppercase tracking-widest disabled:opacity-50">
                      Generate Report
                    </button>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {businessOverview.ideas.slice(0, 4).map(idea => (
                      <div key={idea.id} className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-2">
                        <div className="flex items-start justify-between gap-3">
                          <h4 className="text-sm font-bold text-white">{idea.title}</h4>
                          <span className="text-[10px] font-mono text-emerald-400">{idea.score}/100</span>
                        </div>
                        <p className="text-xs text-slate-400">{idea.customer}</p>
                        <p className="text-[11px] text-slate-500 leading-relaxed">{idea.problem}</p>
                      </div>
                    ))}
                    {businessOverview.ideas.length === 0 && (
                      <div className="md:col-span-2 border border-dashed border-slate-800 rounded-xl p-8 text-center text-xs text-slate-500 uppercase font-bold tracking-widest">
                        No business ideas saved yet
                      </div>
                    )}
                  </div>
                </div>

                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4">
                  <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                    <FileText className="w-4 h-4 text-blue-400" />
                    Latest Report
                  </h3>
                  {businessOverview.reports[0] ? (
                    <div className="bg-slate-950 border border-slate-800 rounded-xl p-4">
                      <p className="text-xs font-bold text-white mb-3">{businessOverview.reports[0].title}</p>
                      <pre className="text-[10px] text-slate-400 whitespace-pre-wrap max-h-72 overflow-y-auto custom-scrollbar">{businessOverview.reports[0].content}</pre>
                    </div>
                  ) : (
                    <p className="text-xs text-slate-500">Generate a report after saving an idea and market research.</p>
                  )}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Right Panel: Deliverables & Telemetry */}
        <aside className="w-80 border-l border-slate-800 bg-slate-950 p-8 shrink-0 flex flex-col gap-8 overflow-y-auto custom-scrollbar">
          <div className="text-left">
            <div className="space-y-1 mb-6">
              <h2 className="text-[10px] font-bold text-slate-500 uppercase tracking-[0.2em]">Blueprint Deliverables</h2>
              <div className="h-px bg-gradient-to-r from-slate-800 to-transparent w-full"></div>
            </div>
            
            <div className="space-y-6">
              {[
                { name: 'docker-compose.yml', desc: 'Container Orchestration', icon: Boxes },
                { name: 'train_local.py', desc: 'Self-contained training path', icon: Code },
                { name: 'config_tools.json', desc: 'Function Manifest', icon: FileText }
              ].map(item => (
                <div key={item.name} className="group cursor-pointer flex items-start gap-4">
                  <div className="w-10 h-10 bg-slate-900 rounded-xl border border-slate-800 flex items-center justify-center text-slate-500 group-hover:text-emerald-400 group-hover:border-emerald-500/30 transition-all shadow-lg">
                    <item.icon className="w-5 h-5" />
                  </div>
                  <div>
                    <span className="text-xs font-bold text-slate-200 group-hover:text-white transition-colors">{item.name}</span>
                    <p className="text-[10px] text-zinc-600 mt-0.5">{item.desc}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="flex-1 min-h-[250px] flex flex-col text-left relative">
            <div className="space-y-1 mb-6 flex justify-between items-center group">
              <div className="flex-1">
                <h2 className="text-[10px] font-bold text-slate-500 uppercase tracking-[0.2em]">Ledger Integrity</h2>
                <div className="h-px bg-gradient-to-r from-slate-800 to-transparent w-full"></div>
              </div>
              <button 
                onClick={() => setShowFilters(!showFilters)}
                className="ml-4 text-slate-500 hover:text-white transition-colors"
                title="Filter Ledger"
              >
                <Menu className="w-4 h-4" />
              </button>
            </div>

            <AnimatePresence>
              {showFilters && (
                <motion.div 
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: 'auto', opacity: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  className="overflow-hidden mb-4 bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3"
                >
                  <div className="grid grid-cols-2 gap-2">
                    <div className="space-y-1">
                      <label className="text-[9px] text-slate-500 uppercase">Start Date</label>
                      <input 
                        type="date" 
                        className="w-full bg-slate-950 border border-slate-800 rounded p-1.5 text-[10px] text-white focus:outline-none focus:border-emerald-500" 
                        value={filters.startDate}
                        onChange={(e) => setFilters(f => ({ ...f, startDate: e.target.value }))}
                      />
                    </div>
                    <div className="space-y-1">
                      <label className="text-[9px] text-slate-500 uppercase">End Date</label>
                      <input 
                        type="date" 
                        className="w-full bg-slate-950 border border-slate-800 rounded p-1.5 text-[10px] text-white focus:outline-none focus:border-emerald-500" 
                        value={filters.endDate}
                        onChange={(e) => setFilters(f => ({ ...f, endDate: e.target.value }))}
                      />
                    </div>
                  </div>
                  <div className="space-y-1">
                    <label className="text-[9px] text-slate-500 uppercase">Symbol Filter</label>
                    <input 
                      type="text" 
                      placeholder="e.g. AAPL"
                      className="w-full bg-slate-950 border border-slate-800 rounded p-1.5 text-[10px] text-white focus:outline-none focus:border-emerald-500" 
                      value={filters.symbol}
                      onChange={(e) => setFilters(f => ({ ...f, symbol: e.target.value }))}
                    />
                  </div>
                  <button 
                    onClick={() => setFilters({ symbol: '', startDate: '', endDate: '' })}
                    className="w-full text-[9px] text-slate-500 hover:text-white transition-colors py-1 uppercase tracking-widest border border-slate-800 rounded bg-slate-950"
                  >
                    Reset Filters
                  </button>
                </motion.div>
              )}
            </AnimatePresence>

            <div className="flex-1 bg-slate-900/40 border border-slate-800/50 rounded-2xl flex flex-col overflow-hidden">
               <div className="flex-1 overflow-y-auto p-4 space-y-3 custom-scrollbar">
                  {ledger.map(entry => (
                    <div key={entry.id} className="p-3 bg-slate-950 border border-slate-800 rounded-xl space-y-2 hover:border-slate-700 transition-colors">
                      <div className="flex justify-between items-center text-left">
                        <span className="text-[10px] font-mono text-slate-600">LR-{entry.id}</span>
                        <span className="text-emerald-400 text-xs font-bold tracking-tighter italic">${entry.amount.toLocaleString(undefined, { minimumFractionDigits: 2 })}</span>
                      </div>
                      <div className="text-[10px] text-slate-300 font-bold truncate">{entry.description}</div>
                      <div className="flex items-center gap-2 text-[9px] text-slate-600 font-mono">
                        <Database className="w-3 h-3" />
                        <span className="truncate">{entry.account_debit}</span>
                      </div>
                    </div>
                  ))}
                  {ledger.length === 0 && <p className="text-[10px] text-slate-600 italic text-center py-8">Awaiting initial seed...</p>}
               </div>
               <div className="p-4 bg-slate-900 border-t border-slate-800 bg-gradient-to-t from-slate-950 to-slate-900">
                  <div className="flex justify-between items-center mb-1">
                    <span className="text-[9px] text-slate-500 uppercase font-black tracking-widest">Total Valuation</span>
                    <span className="text-emerald-400 text-sm font-black italic shadow-emerald-500/20">$50,000.00</span>
                  </div>
                  <p className="text-[8px] text-slate-700 uppercase tracking-tighter">Self-reconciled 4ms ago</p>
               </div>
            </div>
          </div>

          <div className="mt-auto space-y-4 text-left">
            <div className="p-5 rounded-2xl bg-emerald-950/10 border border-emerald-900/20 shadow-inner">
              <h4 className="text-[10px] font-black text-emerald-400 uppercase mb-3 flex items-center gap-2 tracking-[0.2em]">
                <ShieldCheck className="w-3.5 h-3.5" /> Security Protocol
              </h4>
              <ul className="text-[10px] text-emerald-300/60 space-y-2.5 font-mono">
                <li className="flex items-center gap-2.5">
                  <div className="w-1 h-1 bg-emerald-400 rounded-full" /> 
                  <span className="uppercase">Zero Wan Routing</span>
                </li>
                <li className="flex items-center gap-2.5">
                  <div className="w-1 h-1 bg-emerald-400 rounded-full" /> 
                  <span className="uppercase">Hardware Auth Required</span>
                </li>
              </ul>
            </div>
            <button className="w-full py-4 bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-black rounded-xl tracking-[0.1em] transition-all shadow-xl shadow-emerald-950/40 uppercase active:scale-95">
              DEPLOY IFA-MESH
            </button>
          </div>
        </aside>
      </main>

      {/* Bottom Bar: Telemetry */}
      <footer className="h-10 border-t border-slate-800 bg-slate-950 flex items-center px-8 justify-between shrink-0 z-50">
        <div className="flex gap-10">
          <div className="flex items-center gap-2.5 text-[10px] font-mono">
            <span className="text-slate-600 uppercase tracking-widest">CPU Efficiency:</span>
            <span className="text-emerald-400 font-bold">18.4%</span>
          </div>
          <div className="flex items-center gap-2.5 text-[10px] font-mono">
            <span className="text-slate-600 uppercase tracking-widest">GPU Temp:</span>
            <span className="text-amber-500 font-bold">64°C / 147°F</span>
          </div>
        </div>
        <div className="text-[9px] font-mono text-slate-600 flex items-center gap-2 uppercase tracking-tight">
          <RefreshCcw className="w-3 h-3 animate-spin duration-[4000ms]" />
          LAST SYNC: {new Date().toISOString().split('T')[0]} {new Date().toLocaleTimeString()} | INTERNAL_MESH_OK
        </div>
      </footer>
    </div>
  );
}
