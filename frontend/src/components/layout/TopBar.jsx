import React from 'react';
import { useLocation } from 'react-router-dom';
import { Plus, PanelLeftOpen } from 'lucide-react';

const TITLES = {
  '/': 'Chat',
  '/about': 'About Platform',
};

export default function TopBar({
  mode: _mode,
  setMode: _setMode,
  onNewChat,
  isSidebarOpen = true,
  onToggleSidebar,
}) {
  const location = useLocation();
  const pageTitle =
    location.pathname.startsWith('/chat') || location.pathname === '/'
      ? 'Chat'
      : TITLES[location.pathname] || 'Solar Intelligence';

  return (
    <header className="h-14 bg-white border-b border-[#E2E8F0] px-6 flex items-center justify-between sticky top-0 z-20 shrink-0">
      <div className="flex items-center gap-2.5">
        {onToggleSidebar && !isSidebarOpen && (
          <button
            type="button"
            onClick={onToggleSidebar}
            className="p-1.5 rounded-lg border border-[#E2E8F0] hover:bg-[#F8FAFC] text-[#64748B] hover:text-[#0F172A] transition-colors"
            title="Expand sidebar"
          >
            <PanelLeftOpen className="w-4 h-4" />
          </button>
        )}
        <h2 className="text-sm font-semibold text-[#0F172A]">{pageTitle}</h2>
      </div>

      <div className="flex items-center gap-3">
        {/* New chat button */}
        <button
          type="button"
          onClick={onNewChat}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-white border border-[#E2E8F0] hover:border-[#2563EB] text-[#0F172A] hover:text-[#2563EB] transition-colors"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>New chat</span>
        </button>
      </div>
    </header>
  );
}
