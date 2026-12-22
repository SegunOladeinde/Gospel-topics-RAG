"use client";

import { useEffect, useRef, useState } from "react";
import { useChat } from "./hooks/useChat";
import { Sidebar } from "./components/Sidebar";
import { ChatHeader } from "./components/ChatHeader";
import { WelcomeScreen } from "./components/WelcomeScreen";
import { ChatFeed } from "./components/ChatFeed";
import { ChatInput } from "./components/ChatInput";
import { usageLabel } from "@/lib/usage";

export default function Home() {
  const {
    messages, input, setInput, isLoading, isLoadingConversation, error, usage,
    conversations, conversationId, isSignedIn, sendQuestion, handleNewChat, selectConversation,
    deleteConversation, stopGeneration,
  } = useChat();

  // Whether the sidebar shows is decided in CSS (.app-drawer in globals.css),
  // at one breakpoint: below it `drawerOpen` opens the drawer, from it
  // `sidebarCollapsed` hides the column. No JavaScript reads the width.
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const firstInDrawerRef = useRef<HTMLButtonElement>(null);

  const openChats = () => {
    setSidebarCollapsed(false);
    setDrawerOpen(true);
  };
  const closeDrawer = () => setDrawerOpen(false);

  // While the drawer is open: focus starts in it, and Escape closes it and
  // returns focus to the menu button.
  useEffect(() => {
    if (!drawerOpen) return;
    firstInDrawerRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setDrawerOpen(false);
      menuButtonRef.current?.focus();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [drawerOpen]);

  const showWelcome = messages.length === 0 && !isLoadingConversation && !error;

  return (
    <div className="fixed inset-0 flex overflow-clip">
      <Sidebar
        open={drawerOpen}
        collapsed={sidebarCollapsed}
        onClose={() => {
          closeDrawer();
          menuButtonRef.current?.focus();
        }}
        onCollapse={() => {
          setSidebarCollapsed(true);
          closeDrawer();
          // The button that brings it back.
          requestAnimationFrame(() => menuButtonRef.current?.focus());
        }}
        onNewChat={() => {
          handleNewChat();
          closeDrawer();
        }}
        conversations={conversations}
        activeConversationId={conversationId}
        onSelectConversation={(id) => {
          selectConversation(id);
          closeDrawer();
        }}
        onDeleteConversation={deleteConversation}
        isBusy={isLoading}
        isSignedIn={isSignedIn}
        firstFocusRef={firstInDrawerRef}
      />

      <main className="flex min-w-0 flex-1 flex-col">
        <ChatHeader
          onOpenChats={openChats}
          drawerOpen={drawerOpen}
          sidebarCollapsed={sidebarCollapsed}
          menuButtonRef={menuButtonRef}
        />

        {/* The answers scroll here; the question box below stays put. */}
        <div data-chat-scroll className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
          {showWelcome ? (
            <WelcomeScreen onSelect={sendQuestion} disabled={isLoading} />
          ) : (
            <ChatFeed messages={messages} isLoading={isLoading || isLoadingConversation} error={error} />
          )}
        </div>

        <ChatInput
          value={input}
          onChange={setInput}
          onSubmit={sendQuestion}
          isLoading={isLoading || isLoadingConversation}
          usageText={usageLabel(usage)}
          onStop={stopGeneration}
          canStop={isLoading}
        />
      </main>
    </div>
  );
}
