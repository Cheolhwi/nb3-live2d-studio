import { useEffect, useMemo, useRef, useState } from 'react';

export interface SwissSelectOption {
  value: string;
  label: string;
}

interface SwissSelectProps {
  value: string;
  options: SwissSelectOption[];
  onChange: (nextValue: string) => void;
  className?: string;
  menuClassName?: string;
  placeholder?: string;
  ariaLabel?: string;
}

/**
 * Sharp Swiss monochrome custom dropdown replacing OS-native `<select>` popups.
 */
export function SwissSelect({
  value,
  options,
  onChange,
  className = 'w-full h-7 px-2 text-[11px]',
  menuClassName = '',
  placeholder = '请选择...',
  ariaLabel,
}: SwissSelectProps) {
  const [open, setOpen] = useState(false);
  const [openUpward, setOpenUpward] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);

  const selectedOption = useMemo(
    () => options.find((o) => o.value === value) ?? null,
    [options, value]
  );

  useEffect(() => {
    if (!open) return;
    const handleOutside = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('mousedown', handleOutside);
    window.addEventListener('keydown', handleKey);
    return () => {
      window.removeEventListener('mousedown', handleOutside);
      window.removeEventListener('keydown', handleKey);
    };
  }, [open]);

  const toggleOpen = () => {
    if (!open && rootRef.current) {
      const rect = rootRef.current.getBoundingClientRect();
      setOpenUpward(window.innerHeight - rect.bottom < 220 && rect.top > 220);
    }
    setOpen((v) => !v);
  };

  return (
    <div ref={rootRef} className="relative min-w-0">
      <button
        type="button"
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={toggleOpen}
        className={`flex items-center justify-between gap-1.5 bg-paper border transition-colors text-left text-[var(--ink)] cursor-pointer focus:outline-none ${
          open ? 'border-[var(--ink)]' : 'border-[var(--line)] hover:border-[var(--ink)]'
        } ${className}`}
      >
        <span className="truncate">{selectedOption ? selectedOption.label : placeholder}</span>
        <span className="text-[9px] text-[var(--grey)] shrink-0 leading-none">
          {open ? '▴' : '▾'}
        </span>
      </button>

      {open && (
        <div
          role="listbox"
          className={`absolute left-0 right-0 z-50 bg-paper border border-[var(--ink)] shadow-[4px_4px_0_0_rgba(0,0,0,0.08)] max-h-56 overflow-y-auto divide-y divide-[var(--line)]/60 ${
            openUpward ? 'bottom-full mb-1' : 'top-full mt-1'
          } ${menuClassName}`}
        >
          {options.map((opt) => {
            const active = opt.value === value;
            return (
              <button
                key={opt.value}
                type="button"
                role="option"
                aria-selected={active}
                onClick={() => {
                  onChange(opt.value);
                  setOpen(false);
                }}
                className={`w-full px-2 py-1.5 text-left text-[11px] flex items-center justify-between gap-1.5 cursor-pointer transition-colors ${
                  active
                    ? 'bg-[var(--ink)] text-white font-medium'
                    : 'bg-paper text-[var(--ink)] hover:bg-[var(--soft)]'
                }`}
              >
                <span className="truncate">{opt.label}</span>
                {active && <span className="text-[9px] shrink-0">✓</span>}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
