import React from 'react';
import {
  Bot, Edit3, LogOut, Plus, PanelLeftClose, PanelLeftOpen, Trash2
} from 'lucide-react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export type Chat = {
  id: string;
  title: string;
  messages: unknown[];
  createdAt: number;
};

interface ChatSectionProps {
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
}

function ChatSection({
  label, chats, activeId, renamingChatId, renameDraft,
  onRenameDraft, onSelect, onStartRename, onCommitRename, onDelete
}: ChatSectionProps) {
  if (chats.length === 0) return null;
  return (
    <div className="mb-2">
      <div className="px-2 pb-1 pt-3 text-[11px] font-semibold uppercase tracking-wide text-[#9e9c95]">{label}</div>
      {chats.map(chat => (
        <div key={chat.id} className={cn(
          'group flex items-center gap-1 rounded-lg pr-1 transition',
          chat.id === activeId ? 'bg-[#f1efe8] dark:bg-[#2c2c2a]' : 'hover:bg-[#f1efe8] dark:hover:bg-[#2c2c2a]'
        )}>
          {renamingChatId === chat.id ? (
            <input
              value={renameDraft}
              onChange={(e) => onRenameDraft(e.target.value)}
              onBlur={() => onCommitRename(chat.id)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === 'Escape') onCommitRename(chat.id);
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

export interface ChatSidebarProps {
  chats: Chat[];
  activeId: string;
  sidebarOpen: boolean;
  sidebarCollapsed: boolean;
  renamingChatId: string | null;
  renameDraft: string;
  onRenameDraft: (v: string) => void;
  onSelect: (id: string) => void;
  onStartRename: (chat: Chat) => void;
  onCommitRename: (id: string) => void;
  onDelete: (id: string) => void;
  onNew: () => void;
  onLogout: () => void;
  onToggleCollapse: () => void;
}

export function ChatSidebar({
  chats, activeId, sidebarOpen, sidebarCollapsed,
  renamingChatId, renameDraft, onRenameDraft,
  onSelect, onStartRename, onCommitRename, onDelete,
  onNew, onLogout, onToggleCollapse
}: ChatSidebarProps) {
  const now = Date.now();
  const todayChats = chats.filter(c => now - c.createdAt < 24 * 60 * 60 * 1000);
  const olderChats = chats.filter(c => now - c.createdAt >= 24 * 60 * 60 * 1000);

  return (
    <aside className={cn(
      'fixed inset-y-0 left-0 z-40 w-72 border-r border-black/10 bg-white transition-all duration-200 dark:border-white/10 dark:bg-[#222220] md:static md:translate-x-0',
      sidebarOpen ? 'translate-x-0' : '-translate-x-full',
      sidebarCollapsed && 'md:w-0 md:overflow-hidden md:border-r-0'
    )}>
      <div className="flex h-full flex-col overflow-hidden">
        {/* Header */}
        <div className="flex items-center gap-3 border-b border-black/10 px-4 py-4 dark:border-white/10">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#d85a30] text-white">
            <Bot className="h-5 w-5" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-semibold">Esoko AI</div>
            <div className="truncate text-xs text-[#8b877f]">Local brain · always private</div>
          </div>
          <button
            onClick={onToggleCollapse}
            className="hidden h-8 w-8 items-center justify-center rounded-md text-[#8b877f] transition hover:bg-[#f1efe8] hover:text-[#1a1917] dark:hover:bg-[#2c2c2a] dark:hover:text-[#f1efe8] md:flex"
            aria-label="Collapse sidebar"
          >
            <PanelLeftClose className="h-4 w-4" />
          </button>
        </div>

        {/* New chat button */}
        <div className="p-2">
          <button
            onClick={onNew}
            className="flex w-full items-center gap-2 rounded-lg px-3 py-2.5 text-sm font-medium transition hover:bg-[#f1efe8] dark:hover:bg-[#2c2c2a]"
          >
            <Plus className="h-4 w-4" />
            New chat
          </button>
        </div>

        {/* Chat list */}
        <nav className="min-h-0 flex-1 overflow-y-auto px-2 py-1">
          <ChatSection
            label="Today"
            chats={todayChats}
            activeId={activeId}
            renamingChatId={renamingChatId}
            renameDraft={renameDraft}
            onRenameDraft={onRenameDraft}
            onSelect={(id) => onSelect(id)}
            onStartRename={onStartRename}
            onCommitRename={onCommitRename}
            onDelete={onDelete}
          />
          <ChatSection
            label="Earlier"
            chats={olderChats}
            activeId={activeId}
            renamingChatId={renamingChatId}
            renameDraft={renameDraft}
            onRenameDraft={onRenameDraft}
            onSelect={(id) => onSelect(id)}
            onStartRename={onStartRename}
            onCommitRename={onCommitRename}
            onDelete={onDelete}
          />
        </nav>

        {/* Footer */}
        <div className="space-y-2 border-t border-black/10 p-3 dark:border-white/10">
          <div className="flex items-center gap-3 rounded-lg px-2 py-2">
            <div className="flex h-9 w-9 items-center justify-center rounded-full bg-[#c0dd97] text-sm font-semibold text-[#3b6d11]">U</div>
            <div className="min-w-0 flex-1">
              <div className="truncate text-sm font-medium">You</div>
              <div className="truncate text-xs text-[#8b877f]">Local user</div>
            </div>
          </div>
          <button
            onClick={onLogout}
            className="flex w-full items-center gap-2 rounded-lg px-2 py-2 text-sm text-[#8b3a23] transition hover:bg-[#faece7] dark:text-[#f5a07a] dark:hover:bg-[#3d1a0a]"
          >
            <LogOut className="h-4 w-4" />
            Logout local session
          </button>
        </div>
      </div>
    </aside>
  );
}

export function SidebarExpandButton({ onClick }: { onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className="hidden h-8 w-8 items-center justify-center rounded-md border border-black/10 text-[#6b675f] transition hover:bg-[#f1efe8] hover:text-[#1a1917] dark:border-white/10 dark:text-[#b4b2a9] dark:hover:bg-[#2c2c2a] dark:hover:text-[#f1efe8] md:flex"
      aria-label="Expand sidebar"
    >
      <PanelLeftOpen className="h-4 w-4" />
    </button>
  );
}
