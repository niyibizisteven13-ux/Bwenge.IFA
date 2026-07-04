import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUp,
  BookOpen,
  Bot,
  Check,
  ChevronDown,
  Copy,
  FileText,
  Menu,
  Mic,
  Paperclip,
  Plus,
  LogOut,
  Edit3,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCcw,
  Search,
  Settings,
  Share2,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  X
} from 'lucide-react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { RichMarkdown } from './RichMarkdown';
import { SetupWizard } from './components/SetupWizard';


function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

// ─ Session ID ─ persists per browser so memory restores after server restart
const SESSION_KEY = 'esoko-session-id';
function getOrCreateSessionId(): string {
  let id = localStorage.getItem(SESSION_KEY);
  if (!id) {
    id = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
    localStorage.setItem(SESSION_KEY, id);
  }
  return id;
}

const SESSION_ID = getOrCreateSessionId();

type Role = 'user' | 'assistant';
type Message = {
  id: string;
  role: Role;
  content: string;
  servedBy?: string;  // which model served this response
};


type Chat = {
  id: string;
  title: string;
  messages: Message[];
  createdAt: number;
};

type Lesson = {
  question: string;
  answer: string;
  domain: string;
  source: string;
  createdAt: string;
};

const STORAGE_KEY = 'esoko-ai-chats-v1';

const starterPrompts = [
  {
    icon: Sparkles,
    title: 'Check BTC risk',
    prompt: 'Check BTC risk',
    description: 'Use local sync data and risk rules.'
  },
  {
    icon: FileText,
    title: 'Summarize my ledger',
    prompt: 'Summarize my ledger',
    description: 'Review recent local transactions.'
  },
  {
    icon: Search,
    title: 'Search local knowledge',
    prompt: 'Search local knowledge for business planning',
    description: 'Retrieve from local IFA files.'
  },
  {
    icon: Bot,
    title: 'Teach Esoko',
    prompt: 'Teach: when I ask about my offer, ask me for customer, price, and delivery channel.',
    description: 'Improve the local brain by chatting.'
  }
];

function createId() {
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function loadChats(): Chat[] {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveChats(chats: Chat[]) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(chats.slice(0, 24)));
}

function titleFrom(text: string) {
  const clean = text.replace(/\s+/g, ' ').trim();
  return clean.length > 34 ? `${clean.slice(0, 33)}...` : clean || 'New chat';
}

export default function EsokoAI() {
  const [chats, setChats] = useState<Chat[]>(() => loadChats());
  const [activeId, setActiveId] = useState<string>(() => loadChats()[0]?.id || createId());
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [phases, setPhases] = useState<string[]>([]);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [lessons, setLessons] = useState<Lesson[]>([]);
  const [memoryOpen, setMemoryOpen] = useState(false);
  const [correctionTarget, setCorrectionTarget] = useState<{ question: string; answer: string } | null>(null);
  const [correctionDraft, setCorrectionDraft] = useState('');
  const [renamingChatId, setRenamingChatId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const messagesRef = useRef<HTMLDivElement>(null);

  const activeChat = useMemo(() => {
    return chats.find(chat => chat.id === activeId) || {
      id: activeId,
      title: 'New chat',
      messages: [],
      createdAt: Date.now()
    };
  }, [activeId, chats]);

  useEffect(() => {
    saveChats(chats);
  }, [chats]);

  useEffect(() => {
    messagesRef.current?.scrollTo({ top: messagesRef.current.scrollHeight, behavior: 'smooth' });
  }, [activeChat.messages, phases]);

  useEffect(() => {
    if (!textareaRef.current) return;
    textareaRef.current.style.height = 'auto';
    textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 132)}px`;
  }, [input]);

  function commitChat(nextChat: Chat) {
    setChats(prev => {
      const without = prev.filter(chat => chat.id !== nextChat.id);
      return [nextChat, ...without];
    });
    setActiveId(nextChat.id);
  }

  function newChat() {
    const id = createId();
    setActiveId(id);
    setPhases([]);
    setInput('');
    setSidebarOpen(false);
  }

  function logoutLocalSession() {
    localStorage.removeItem(STORAGE_KEY);
    setChats([]);
    setActiveId(createId());
    setInput('');
    setPhases([]);
    setSidebarOpen(false);
  }

  async function fetchLessons() {
    const response = await fetch('/api/memory/lessons');
    const data = await response.json();
    setLessons(data.lessons || []);
  }

  async function openMemory() {
    setMemoryOpen(true);
    await fetchLessons();
  }

  async function teachLesson(question: string, answer: string) {
    await fetch('/api/memory/teach', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, answer, agentType: 'Quant' })
    });
    await fetchLessons();
  }

  async function deleteLesson(question: string) {
    await fetch('/api/memory/lessons', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question })
    });
    await fetchLessons();
  }

  function startRename(chat: Chat) {
    setRenamingChatId(chat.id);
    setRenameDraft(chat.title);
  }

  function commitRename(chatId: string) {
    const clean = renameDraft.trim();
    if (clean) {
      setChats(prev => prev.map(chat => chat.id === chatId ? { ...chat, title: clean } : chat));
    }
    setRenamingChatId(null);
    setRenameDraft('');
  }

  function deleteChat(chatId: string) {
    setChats(prev => prev.filter(chat => chat.id !== chatId));
    if (activeId === chatId) setActiveId(createId());
  }

  function appendMessage(chat: Chat, message: Message) {
    return { ...chat, messages: [...chat.messages, message] };
  }

  function updateAssistantMessage(chatId: string, messageId: string, content: string) {
    setChats(prev => prev.map(chat => {
      if (chat.id !== chatId) return chat;
      return {
        ...chat,
        messages: chat.messages.map(message => (
          message.id === messageId ? { ...message, content } : message
        ))
      };
    }));
  }

  async function sendMessage(textOverride?: string) {
    const text = (textOverride ?? input).trim();
    if (!text || isStreaming) return;

    const chatBase = activeChat.messages.length === 0
      ? { ...activeChat, title: titleFrom(text), createdAt: Date.now() }
      : activeChat;
    const userMessage: Message = { id: createId(), role: 'user', content: text };
    const assistantId = createId();
    const assistantMessage: Message = { id: assistantId, role: 'assistant', content: '' };
    const nextChat = appendMessage(appendMessage(chatBase, userMessage), assistantMessage);

    commitChat(nextChat);
    setInput('');
    setIsStreaming(true);
    setPhases([]);

    try {
      const mathResponse = await fetch('/api/math/solve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: text })
      });

      if (mathResponse.ok) {
        const mathData = await mathResponse.json();
        updateAssistantMessage(nextChat.id, assistantId, mathData.text || [
          `Problem: ${mathData.problem}`,
          ...(Array.isArray(mathData.steps) ? mathData.steps.map((step: string, index: number) => `Step ${index + 1}: ${step}`) : []),
          `Answer: ${mathData.answer}`
        ].join('\n'));
        return;
      }

      const response = await fetch('/api/reason/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: text, agentType: 'Quant', sessionId: SESSION_ID })
      });

      if (!response.body) throw new Error('No streaming body returned.');

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let answer = '';

      let servedBy = '';

      const handleEvent = (raw: string) => {
        const eventName = raw.match(/^event:\s*(.+)$/m)?.[1]?.trim();
        const dataLine = raw.match(/^data:\s*(.+)$/m)?.[1];
        if (!eventName || !dataLine) return;
        const data = JSON.parse(dataLine);

        if (eventName === 'phase') {
          setPhases(prev => [...prev, data.message]);
        }

        if (eventName === 'meta') {
          servedBy = data.servedBy || '';
        }

        if (eventName === 'token') {
          answer += data.token;
          updateAssistantMessage(nextChat.id, assistantId, answer);
        }

        if (eventName === 'done' && servedBy) {
          // tag the final message with which model served it
          setChats(prev => prev.map(c =>
            c.id === nextChat.id
              ? { ...c, messages: c.messages.map(m => m.id === assistantId ? { ...m, servedBy } : m) }
              : c
          ));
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
    } catch {
      updateAssistantMessage(nextChat.id, assistantId, 'I could not reach the local Esoko brain. Please check that the local server is running.');
    } finally {
      setIsStreaming(false);
      setPhases([]);
    }
  }

  function handleKeyDown(event: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  }

  function copyMessage(message: Message) {
    navigator.clipboard.writeText(message.content);
    setCopiedId(message.id);
    setTimeout(() => setCopiedId(null), 1200);
  }

  function regenerateLast() {
    const lastUser = [...activeChat.messages].reverse().find(message => message.role === 'user');
    if (lastUser) sendMessage(lastUser.content);
  }

  function startCorrection(message: Message) {
    const index = activeChat.messages.findIndex(item => item.id === message.id);
    const previousUser = activeChat.messages.slice(0, index).reverse().find(item => item.role === 'user');
    if (!previousUser) return;
    setCorrectionTarget({ question: previousUser.content, answer: message.content });
    setCorrectionDraft(message.content);
  }

  async function saveCorrection() {
    if (!correctionTarget || !correctionDraft.trim()) return;
    await teachLesson(correctionTarget.question, correctionDraft.trim());
    setCorrectionTarget(null);
    setCorrectionDraft('');
  }

  const todayChats = chats.filter(chat => Date.now() - chat.createdAt < 24 * 60 * 60 * 1000);
  const olderChats = chats.filter(chat => Date.now() - chat.createdAt >= 24 * 60 * 60 * 1000);

  return (
    <div className="h-screen overflow-hidden bg-[#f5f4f0] text-[#1a1917] dark:bg-[#171614] dark:text-[#f1efe8]">
      <div className="flex h-full overflow-hidden">
        <aside className={cn(
          'fixed inset-y-0 left-0 z-40 w-72 border-r border-black/10 bg-white transition-all duration-200 dark:border-white/10 dark:bg-[#222220] md:static md:translate-x-0',
          sidebarOpen ? 'translate-x-0' : '-translate-x-full',
          sidebarCollapsed && 'md:w-0 md:overflow-hidden md:border-r-0'
        )}>
          <div className="flex h-full flex-col overflow-hidden">
            <div className="flex items-center gap-3 border-b border-black/10 px-4 py-4 dark:border-white/10">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#d85a30] text-white">
                <Bot className="h-5 w-5" />
              </div>
              <div>
                <div className="text-lg font-semibold tracking-tight">Esoko AI</div>
                <div className="text-xs text-[#77736b] dark:text-[#a7a39a]">Self-contained agent</div>
              </div>
              <button className="ml-auto rounded-md p-2 text-[#77736b] transition hover:bg-[#f1efe8] hover:text-[#1a1917] dark:hover:bg-[#2c2c2a] md:hidden" onClick={() => setSidebarOpen(false)} aria-label="Close sidebar">
                <X className="h-5 w-5" />
              </button>
              <button className="ml-auto hidden rounded-md p-2 text-[#77736b] transition hover:bg-[#f1efe8] hover:text-[#1a1917] dark:hover:bg-[#2c2c2a] md:flex" onClick={() => setSidebarCollapsed(true)} aria-label="Collapse sidebar" title="Close sidebar">
                <PanelLeftClose className="h-5 w-5" />
              </button>
            </div>

            <div className="p-3">
              <button
                onClick={newChat}
                className="flex w-full items-center gap-2 rounded-lg border border-black/20 px-3 py-2.5 text-sm font-medium text-[#4e4a43] transition hover:bg-[#f1efe8] dark:border-white/20 dark:text-[#dedbd2] dark:hover:bg-[#2c2c2a]"
              >
                <Plus className="h-4 w-4" />
                New chat
              </button>
              <button
                onClick={openMemory}
                className="mt-2 flex w-full items-center gap-2 rounded-lg border border-black/10 px-3 py-2.5 text-sm font-medium text-[#4e4a43] transition hover:bg-[#f1efe8] dark:border-white/10 dark:text-[#dedbd2] dark:hover:bg-[#2c2c2a]"
              >
                <BookOpen className="h-4 w-4" />
                Memory
              </button>
            </div>

            <nav className="custom-scrollbar flex-1 overflow-y-auto px-2 pb-3">
              <ChatSection
                label="Today"
                chats={todayChats}
                activeId={activeId}
                renamingChatId={renamingChatId}
                renameDraft={renameDraft}
                onRenameDraft={setRenameDraft}
                onSelect={(id) => { setActiveId(id); setSidebarOpen(false); }}
                onStartRename={startRename}
                onCommitRename={commitRename}
                onDelete={deleteChat}
              />
              <ChatSection
                label="Earlier"
                chats={olderChats}
                activeId={activeId}
                renamingChatId={renamingChatId}
                renameDraft={renameDraft}
                onRenameDraft={setRenameDraft}
                onSelect={(id) => { setActiveId(id); setSidebarOpen(false); }}
                onStartRename={startRename}
                onCommitRename={commitRename}
                onDelete={deleteChat}
              />
            </nav>

            <div className="space-y-2 border-t border-black/10 p-3 dark:border-white/10">
              <div className="flex items-center gap-3 rounded-lg px-2 py-2">
                <div className="flex h-9 w-9 items-center justify-center rounded-full bg-[#c0dd97] text-sm font-semibold text-[#3b6d11]">U</div>
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-medium">You</div>
                  <div className="truncate text-xs text-[#8b877f]">Local user</div>
                </div>
              </div>
              <button
                onClick={logoutLocalSession}
                className="flex w-full items-center gap-2 rounded-lg px-2 py-2 text-sm text-[#8b3a23] transition hover:bg-[#faece7] dark:text-[#f5a07a] dark:hover:bg-[#3d1a0a]"
              >
                <LogOut className="h-4 w-4" />
                Logout local session
              </button>
            </div>
          </div>
        </aside>

        {sidebarOpen && <div className="fixed inset-0 z-30 bg-black/30 md:hidden" onClick={() => setSidebarOpen(false)} />}

        <main className="flex min-w-0 flex-1 flex-col overflow-hidden">
          <header className="flex shrink-0 items-center justify-between border-b border-black/10 bg-white px-4 py-3 dark:border-white/10 dark:bg-[#222220]">
            <div className="flex items-center gap-2">
              {sidebarCollapsed && (
                <button className="hidden rounded-lg border border-black/10 p-2 text-[#68645d] transition hover:bg-[#f1efe8] hover:text-[#1a1917] dark:border-white/10 dark:text-[#b4b2a9] dark:hover:bg-[#2c2c2a] md:flex" onClick={() => setSidebarCollapsed(false)} aria-label="Open sidebar" title="Open sidebar">
                  <PanelLeftOpen className="h-5 w-5" />
                </button>
              )}
              <button className="rounded-lg border border-black/10 p-2 text-[#68645d] md:hidden dark:border-white/10 dark:text-[#b4b2a9]" onClick={() => setSidebarOpen(true)} aria-label="Open sidebar">
                <Menu className="h-5 w-5" />
              </button>
              <button className="flex items-center gap-2 rounded-full border border-black/20 px-3 py-2 text-sm font-medium dark:border-white/20">
                <span className="h-2 w-2 rounded-full bg-[#d85a30]" />
                Esoko Local Agent
                <ChevronDown className="h-3.5 w-3.5 text-[#918d84]" />
              </button>
            </div>
            <div className="flex gap-2">
              <TopButton icon={Search} label="Search chats" />
              <TopButton icon={Share2} label="Share chat" />
              <TopButton icon={Settings} label="Settings" />
            </div>
          </header>

          <section ref={messagesRef} className="custom-scrollbar min-h-0 flex-1 overflow-y-auto">
            {activeChat.messages.length === 0 ? (
              <Welcome sendMessage={sendMessage} />
            ) : (
              <div className="mx-auto flex w-full max-w-4xl flex-col gap-5 px-4 py-6">
                {activeChat.messages.map(message => (
                  <MessageRow
                    key={message.id}
                    message={message}
                    copied={copiedId === message.id}
                    onCopy={() => copyMessage(message)}
                    onRegenerate={regenerateLast}
                    onCorrect={() => startCorrection(message)}
                  />
                ))}
                {isStreaming && phases.length > 0 && (
                  <div className="ml-11 max-w-xl rounded-lg border border-black/10 bg-white px-4 py-3 text-xs text-[#6b675f] shadow-sm dark:border-white/10 dark:bg-[#222220] dark:text-[#b4b2a9]">
                    <div className="mb-2 flex items-center gap-2 font-medium text-[#d85a30]">
                      <span className="h-2 w-2 animate-pulse rounded-full bg-[#d85a30]" />
                      Esoko is working
                    </div>
                    <div className="space-y-1">
                      {phases.slice(-3).map((phase, index) => (
                        <div key={`${phase}-${index}`}>{phase}</div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>

          <footer className="shrink-0 border-t border-black/10 bg-white px-4 py-3 dark:border-white/10 dark:bg-[#222220]">
            <div className="mx-auto max-w-4xl">
              <div className="rounded-2xl border border-black/20 bg-[#f1efe8] p-2 transition focus-within:border-[#d85a30] focus-within:shadow-[0_0_0_3px_rgba(216,90,48,0.12)] dark:border-white/20 dark:bg-[#2c2c2a]">
                <div className="flex items-end gap-2">
                  <textarea
                    ref={textareaRef}
                    rows={1}
                    value={input}
                    onChange={(event) => setInput(event.target.value)}
                    onKeyDown={handleKeyDown}
                    placeholder="Message Esoko AI..."
                    className="max-h-32 min-h-8 flex-1 resize-none bg-transparent px-2 py-2 text-sm leading-6 text-inherit outline-none placeholder:text-[#9e9c95]"
                    disabled={isStreaming}
                  />
                  <button
                    onClick={() => sendMessage()}
                    disabled={!input.trim() || isStreaming}
                    className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#d85a30] text-white transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
                    aria-label="Send message"
                  >
                    <ArrowUp className="h-4 w-4" />
                  </button>
                </div>
              </div>
              <div className="mt-2 flex items-center justify-between gap-3 text-xs text-[#8b877f]">
                <div className="flex gap-1">
                  <UtilityButton icon={Paperclip} label="Attach" />
                  <UtilityButton icon={Search} label="Search" />
                  <UtilityButton icon={Mic} label="Voice" />
                </div>
                <span className="hidden sm:inline">Enter to send - Shift+Enter for new line - Local only</span>
              </div>
            </div>
          </footer>
        </main>
      </div>
      {memoryOpen && (
        <MemoryPanel
          lessons={lessons}
          onClose={() => setMemoryOpen(false)}
          onDelete={deleteLesson}
          onRefresh={fetchLessons}
        />
      )}
      {correctionTarget && (
        <CorrectionPanel
          question={correctionTarget.question}
          value={correctionDraft}
          onChange={setCorrectionDraft}
          onCancel={() => setCorrectionTarget(null)}
          onSave={saveCorrection}
        />
      )}
      {/* First-run setup wizard — shows once, auto-dismissed */}
      <SetupWizard />
    </div>
  );
}


function ChatSection({
  label,
  chats,
  activeId,
  renamingChatId,
  renameDraft,
  onRenameDraft,
  onSelect,
  onStartRename,
  onCommitRename,
  onDelete
}: {
  label: string;
  chats: Chat[];
  activeId: string;
  renamingChatId: string | null;
  renameDraft: string;
  onRenameDraft: (value: string) => void;
  onSelect: (id: string) => void;
  onStartRename: (chat: Chat) => void;
  onCommitRename: (chatId: string) => void;
  onDelete: (chatId: string) => void;
}) {
  if (chats.length === 0) return null;
  return (
    <div className="mb-2">
      <div className="px-2 pb-1 pt-3 text-[11px] font-semibold uppercase tracking-wide text-[#9e9c95]">{label}</div>
      {chats.map(chat => (
        <div key={chat.id} className={cn(
          'group flex items-center gap-1 rounded-lg pr-1 transition',
          chat.id === activeId
            ? 'bg-[#f1efe8] dark:bg-[#2c2c2a]'
            : 'hover:bg-[#f1efe8] dark:hover:bg-[#2c2c2a]'
        )}>
          {renamingChatId === chat.id ? (
            <input
              value={renameDraft}
              onChange={(event) => onRenameDraft(event.target.value)}
              onBlur={() => onCommitRename(chat.id)}
              onKeyDown={(event) => {
                if (event.key === 'Enter') onCommitRename(chat.id);
                if (event.key === 'Escape') onCommitRename(chat.id);
              }}
              autoFocus
              className="min-w-0 flex-1 rounded-md bg-transparent px-3 py-2 text-sm outline-none"
            />
          ) : (
            <button
              onClick={() => onSelect(chat.id)}
              className={cn(
                'min-w-0 flex-1 truncate px-3 py-2 text-left text-sm',
                chat.id === activeId
                  ? 'font-medium text-[#1a1917] dark:text-[#f1efe8]'
                  : 'text-[#66625b] hover:text-[#1a1917] dark:text-[#b4b2a9] dark:hover:text-[#f1efe8]'
              )}
            >
              {chat.title}
            </button>
          )}
          <button onClick={() => onStartRename(chat)} className="hidden rounded p-1 text-[#8b877f] hover:text-[#1a1917] group-hover:block dark:hover:text-[#f1efe8]" aria-label="Rename chat">
            <Edit3 className="h-3.5 w-3.5" />
          </button>
          <button onClick={() => onDelete(chat.id)} className="hidden rounded p-1 text-[#8b877f] hover:text-[#8b3a23] group-hover:block" aria-label="Delete chat">
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        </div>
      ))}
    </div>
  );
}

function Welcome({ sendMessage }: { sendMessage: (text: string) => void }) {
  return (
    <div className="flex min-h-full items-center justify-center px-4 py-10 text-center">
      <div className="w-full max-w-3xl">
        <h1 className="font-serif text-4xl leading-tight tracking-tight text-[#1a1917] dark:text-[#f1efe8] sm:text-5xl">
          What can I help with?
        </h1>
        <p className="mt-3 text-sm text-[#6b675f] dark:text-[#b4b2a9]">
          Ask anything. Esoko AI thinks with your local data, training memory, and tools.
        </p>
        <div className="mt-10 grid gap-3 sm:grid-cols-2">
          {starterPrompts.map(item => {
            const Icon = item.icon;
            return (
              <button
                key={item.title}
                onClick={() => sendMessage(item.prompt)}
                className="rounded-xl border border-black/20 bg-white p-4 text-left transition hover:border-[#d85a30] hover:bg-[#faece7] dark:border-white/15 dark:bg-[#222220] dark:hover:border-[#d85a30] dark:hover:bg-[#3d1a0a]"
              >
                <Icon className="mb-3 h-5 w-5 text-[#d85a30]" />
                <div className="font-medium">{item.title}</div>
                <div className="mt-1 text-sm text-[#6b675f] dark:text-[#b4b2a9]">{item.description}</div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function MemoryPanel({
  lessons,
  onClose,
  onDelete,
  onRefresh
}: {
  lessons: Lesson[];
  onClose: () => void;
  onDelete: (question: string) => void;
  onRefresh: () => void;
}) {
  return (
    <div className="fixed inset-0 z-50 bg-black/35 p-3 backdrop-blur-sm sm:p-6" role="dialog" aria-modal="true" aria-label="Memory manager">
      <div className="ml-auto flex h-full w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-black/10 bg-white shadow-2xl dark:border-white/10 dark:bg-[#222220]">
        <div className="flex items-center justify-between border-b border-black/10 px-4 py-3 dark:border-white/10">
          <div>
            <div className="flex items-center gap-2 font-semibold">
              <BookOpen className="h-4 w-4 text-[#d85a30]" />
              Trained Memory
            </div>
            <div className="text-xs text-[#8b877f]">Responses Esoko learned from your corrections.</div>
          </div>
          <div className="flex gap-2">
            <button onClick={onRefresh} className="rounded-lg border border-black/10 p-2 text-[#6b675f] transition hover:bg-[#f1efe8] dark:border-white/10 dark:text-[#b4b2a9] dark:hover:bg-[#2c2c2a]" aria-label="Refresh memory">
              <RefreshCcw className="h-4 w-4" />
            </button>
            <button onClick={onClose} className="rounded-lg border border-black/10 p-2 text-[#6b675f] transition hover:bg-[#f1efe8] dark:border-white/10 dark:text-[#b4b2a9] dark:hover:bg-[#2c2c2a]" aria-label="Close memory">
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div className="custom-scrollbar min-h-0 flex-1 overflow-y-auto p-4">
          {lessons.length === 0 ? (
            <div className="rounded-xl border border-dashed border-black/20 p-6 text-sm text-[#6b675f] dark:border-white/15 dark:text-[#b4b2a9]">
              No trained lessons yet. When Esoko gives a weak answer, press the bad-response button and save the better response.
            </div>
          ) : (
            <div className="space-y-3">
              {lessons.map((lesson) => (
                <article key={`${lesson.question}-${lesson.createdAt}`} className="rounded-xl border border-black/10 bg-[#f5f4f0] p-4 dark:border-white/10 dark:bg-[#171614]">
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="text-xs font-semibold uppercase tracking-wide text-[#d85a30]">Question</div>
                      <div className="mt-1 break-words text-sm font-medium">{lesson.question}</div>
                    </div>
                    <button onClick={() => onDelete(lesson.question)} className="shrink-0 rounded-lg p-2 text-[#8b877f] transition hover:bg-[#faece7] hover:text-[#8b3a23] dark:hover:bg-[#3d1a0a]" aria-label="Delete lesson">
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                  <div className="mt-3 text-xs font-semibold uppercase tracking-wide text-[#9e9c95]">Saved response</div>
                  <p className="mt-1 whitespace-pre-wrap text-sm leading-6 text-[#4e4a43] dark:text-[#dedbd2]">{lesson.answer}</p>
                  <div className="mt-3 text-xs text-[#9e9c95]">{lesson.source} - {lesson.createdAt}</div>
                </article>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function CorrectionPanel({
  question,
  value,
  onChange,
  onCancel,
  onSave
}: {
  question: string;
  value: string;
  onChange: (value: string) => void;
  onCancel: () => void;
  onSave: () => void;
}) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/35 p-4 backdrop-blur-sm" role="dialog" aria-modal="true" aria-label="Train response">
      <div className="w-full max-w-xl rounded-2xl border border-black/10 bg-white shadow-2xl dark:border-white/10 dark:bg-[#222220]">
        <div className="border-b border-black/10 px-4 py-3 dark:border-white/10">
          <div className="font-semibold">Train this response</div>
          <div className="mt-1 text-xs text-[#8b877f]">Esoko will save this answer and use it immediately for the same or similar question.</div>
        </div>
        <div className="space-y-3 p-4">
          <div className="rounded-xl bg-[#f5f4f0] p-3 text-sm dark:bg-[#171614]">
            <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-[#9e9c95]">User asked</div>
            {question}
          </div>
          <textarea
            value={value}
            onChange={(event) => onChange(event.target.value)}
            className="min-h-40 w-full resize-y rounded-xl border border-black/15 bg-[#f5f4f0] p-3 text-sm leading-6 outline-none transition focus:border-[#d85a30] dark:border-white/15 dark:bg-[#171614]"
            placeholder="Write the answer Esoko should remember..."
          />
        </div>
        <div className="flex justify-end gap-2 border-t border-black/10 px-4 py-3 dark:border-white/10">
          <button onClick={onCancel} className="rounded-lg px-3 py-2 text-sm text-[#6b675f] transition hover:bg-[#f1efe8] dark:text-[#b4b2a9] dark:hover:bg-[#2c2c2a]">
            Cancel
          </button>
          <button onClick={onSave} disabled={!value.trim()} className="rounded-lg bg-[#d85a30] px-3 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40">
            Save training
          </button>
        </div>
      </div>
    </div>
  );
}

function MessageRow({ message, copied, onCopy, onRegenerate, onCorrect }: {
  key?: React.Key;
  message: Message;
  copied: boolean;
  onCopy: () => void;
  onRegenerate: () => void;
  onCorrect: () => void;
}) {
  const isUser = message.role === 'user';
  const badgeLabel: Record<string, string> = {
    nvidia_nim: 'NIM', gemini: 'Gemini', gpt2: 'GPT-2',
    colab_model: 'Colab', local: 'Local', selfbrain_local_research: 'SelfBrain'
  };
  return (
    <div className={cn('flex gap-3', isUser && 'flex-row-reverse')}>
      <div className={cn(
        'mt-1 flex h-8 w-8 shrink-0 items-center justify-center text-sm font-semibold',
        isUser
          ? 'rounded-full bg-[#c0dd97] text-[#3b6d11]'
          : 'rounded-lg bg-[#d85a30] text-white'
      )}>
        {isUser ? 'U' : 'E'}
      </div>
      <div className={cn('flex max-w-[82%] flex-col', isUser ? 'items-end' : 'items-start')}>
        <div className={cn(
          'rounded-2xl px-4 py-3 text-sm leading-7',
          isUser && 'whitespace-pre-wrap',
          isUser
            ? 'rounded-tr bg-[#d85a30] text-white'
            : 'rounded-tl border border-black/10 bg-white text-[#1a1917] dark:border-white/10 dark:bg-[#222220] dark:text-[#f1efe8]'
        )}>
          {message.content ? (
            isUser ? message.content : <RichMarkdown content={message.content} />
          ) : (
            <span className="inline-flex items-center gap-1 py-1">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#9e9c95]" />
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#9e9c95] [animation-delay:150ms]" />
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#9e9c95] [animation-delay:300ms]" />
            </span>
          )}
        </div>
        {!isUser && message.content && (
          <div className="mt-1 flex items-center gap-2">
            <div className="flex gap-1 opacity-70 transition hover:opacity-100">
              <MessageButton onClick={onCopy} label="Copy" icon={copied ? Check : Copy} />
              <MessageButton onClick={() => undefined} label="Good response" icon={ThumbsUp} />
              <MessageButton onClick={onCorrect} label="Bad response" icon={ThumbsDown} />
              <MessageButton onClick={onRegenerate} label="Regenerate" icon={RefreshCcw} />
            </div>
            {message.servedBy && (
              <span className="rounded-full border border-black/10 px-2 py-0.5 text-[10px] font-medium text-[#8b877f] dark:border-white/10 dark:text-[#6b675f]">
                {badgeLabel[message.servedBy] ?? message.servedBy}
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}


function TopButton({ icon: Icon, label }: { icon: React.ElementType; label: string }) {
  return (
    <button className="flex h-9 w-9 items-center justify-center rounded-lg border border-black/10 text-[#6b675f] transition hover:bg-[#f1efe8] hover:text-[#1a1917] dark:border-white/10 dark:text-[#b4b2a9] dark:hover:bg-[#2c2c2a] dark:hover:text-[#f1efe8]" aria-label={label} title={label}>
      <Icon className="h-4 w-4" />
    </button>
  );
}

function UtilityButton({ icon: Icon, label }: { icon: React.ElementType; label: string }) {
  return (
    <button className="flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-[#77736b] transition hover:bg-[#f1efe8] hover:text-[#1a1917] dark:text-[#b4b2a9] dark:hover:bg-[#2c2c2a] dark:hover:text-[#f1efe8]" type="button">
      <Icon className="h-3.5 w-3.5" />
      {label}
    </button>
  );
}

function MessageButton({ icon: Icon, label, onClick }: { icon: React.ElementType; label: string; onClick: () => void }) {
  return (
    <button onClick={onClick} className="flex h-7 w-7 items-center justify-center rounded-md border border-black/10 bg-white text-[#8b877f] transition hover:bg-[#f1efe8] hover:text-[#1a1917] dark:border-white/10 dark:bg-[#222220] dark:hover:bg-[#2c2c2a] dark:hover:text-[#f1efe8]" title={label} aria-label={label}>
      <Icon className="h-3.5 w-3.5" />
    </button>
  );
}
