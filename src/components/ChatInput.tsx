import React, { useRef, useEffect } from 'react';
import { ArrowUp, Mic, Paperclip, Search } from 'lucide-react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export interface ChatInputProps {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  disabled?: boolean;
  placeholder?: string;
}

export function ChatInput({
  value, onChange, onSend, disabled = false,
  placeholder = 'Message Esoko AI...'
}: ChatInputProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-resize textarea
  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = 'auto';
    ta.style.height = `${Math.min(ta.scrollHeight, 128)}px`;
  }, [value]);

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      onSend();
    }
  }

  return (
    <footer className="shrink-0 border-t border-black/10 bg-white px-4 py-3 dark:border-white/10 dark:bg-[#222220]">
      <div className="mx-auto max-w-4xl">
        <div className="rounded-2xl border border-black/20 bg-[#f1efe8] p-2 transition focus-within:border-[#d85a30] focus-within:shadow-[0_0_0_3px_rgba(216,90,48,0.12)] dark:border-white/20 dark:bg-[#2c2c2a]">
          <div className="flex items-end gap-2">
            <textarea
              ref={textareaRef}
              rows={1}
              value={value}
              onChange={(e) => onChange(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={placeholder}
              className="max-h-32 min-h-8 flex-1 resize-none bg-transparent px-2 py-2 text-sm leading-6 text-inherit outline-none placeholder:text-[#9e9c95]"
              disabled={disabled}
            />
            <button
              onClick={onSend}
              disabled={!value.trim() || disabled}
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
          <span className="hidden sm:inline">Enter to send · Shift+Enter for new line</span>
        </div>
      </div>
    </footer>
  );
}

function UtilityButton({ icon: Icon, label }: { icon: React.ElementType; label: string }) {
  return (
    <button
      className="flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-[#77736b] transition hover:bg-[#f1efe8] hover:text-[#1a1917] dark:text-[#b4b2a9] dark:hover:bg-[#2c2c2a] dark:hover:text-[#f1efe8]"
      type="button"
      aria-label={label}
    >
      <Icon className="h-3.5 w-3.5" />
      {label}
    </button>
  );
}
