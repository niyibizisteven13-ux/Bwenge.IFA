import React from 'react';
import { Check, Copy, RefreshCcw, ThumbsDown, ThumbsUp } from 'lucide-react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { RichMarkdown } from '../RichMarkdown';

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export type ChatMessageProps = {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  servedBy?: string;
  copied?: boolean;
  onCopy?: () => void;
  onRegenerate?: () => void;
  onCorrect?: () => void;
};

/** Human-readable badge labels for each model/source */
const SERVED_BY_LABEL: Record<string, string> = {
  nvidia_nim: 'NIM',
  gemini: 'Gemini',
  gpt2: 'GPT-2',
  colab_model: 'Colab',
  local: 'Local',
  selfbrain_local_research: 'SelfBrain',
};

function MessageActionButton({
  icon: Icon, label, onClick
}: { icon: React.ElementType; label: string; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className="flex h-7 w-7 items-center justify-center rounded-md border border-black/10 bg-white text-[#8b877f] transition hover:bg-[#f1efe8] hover:text-[#1a1917] dark:border-white/10 dark:bg-[#222220] dark:hover:bg-[#2c2c2a] dark:hover:text-[#f1efe8]"
      title={label}
      aria-label={label}
    >
      <Icon className="h-3.5 w-3.5" />
    </button>
  );
}

export function ChatMessage({
  role, content, servedBy, copied = false,
  onCopy = () => {}, onRegenerate = () => {}, onCorrect = () => {}
}: ChatMessageProps) {
  const isUser = role === 'user';

  return (
    <div className={cn('flex gap-3 animate-in fade-in slide-in-from-bottom-2 duration-200', isUser && 'flex-row-reverse')}>
      {/* Avatar */}
      <div className={cn(
        'mt-1 flex h-8 w-8 shrink-0 items-center justify-center text-sm font-semibold',
        isUser
          ? 'rounded-full bg-[#c0dd97] text-[#3b6d11]'
          : 'rounded-lg bg-[#d85a30] text-white'
      )}>
        {isUser ? 'U' : 'E'}
      </div>

      {/* Content */}
      <div className={cn('flex max-w-[82%] flex-col', isUser ? 'items-end' : 'items-start')}>
        <div className={cn(
          'rounded-2xl px-4 py-3 text-sm leading-7',
          isUser && 'whitespace-pre-wrap',
          isUser
            ? 'rounded-tr bg-[#d85a30] text-white'
            : 'rounded-tl border border-black/10 bg-white text-[#1a1917] dark:border-white/10 dark:bg-[#222220] dark:text-[#f1efe8]'
        )}>
          {content ? (
            isUser ? content : <RichMarkdown content={content} />
          ) : (
            <span className="inline-flex items-center gap-1 py-1">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#9e9c95]" />
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#9e9c95] [animation-delay:150ms]" />
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#9e9c95] [animation-delay:300ms]" />
            </span>
          )}
        </div>

        {/* Action bar (assistant only) */}
        {!isUser && content && (
          <div className="mt-1.5 flex items-center gap-2">
            <div className="flex gap-1 opacity-60 transition hover:opacity-100">
              <MessageActionButton onClick={onCopy}      label="Copy"           icon={copied ? Check : Copy} />
              <MessageActionButton onClick={() => {}}    label="Good response"  icon={ThumbsUp} />
              <MessageActionButton onClick={onCorrect}   label="Bad response"   icon={ThumbsDown} />
              <MessageActionButton onClick={onRegenerate} label="Regenerate"    icon={RefreshCcw} />
            </div>
            {/* Model badge */}
            {servedBy && (
              <span className="rounded-full border border-black/10 px-2 py-0.5 text-[10px] font-medium text-[#8b877f] dark:border-white/10 dark:text-[#6b675f]">
                {SERVED_BY_LABEL[servedBy] ?? servedBy}
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

/** Typing / streaming indicator shown while the AI is responding */
export function StreamingIndicator({ phases }: { phases: string[] }) {
  if (phases.length === 0) return null;
  return (
    <div className="ml-11 max-w-xl rounded-lg border border-black/10 bg-white px-4 py-3 text-xs text-[#6b675f] shadow-sm dark:border-white/10 dark:bg-[#222220] dark:text-[#b4b2a9]">
      <div className="mb-2 flex items-center gap-2 font-medium text-[#d85a30]">
        <span className="h-2 w-2 animate-pulse rounded-full bg-[#d85a30]" />
        Esoko is working
      </div>
      <div className="space-y-1">
        {phases.slice(-3).map((phase, i) => (
          <div key={`${phase}-${i}`}>{phase}</div>
        ))}
      </div>
    </div>
  );
}
