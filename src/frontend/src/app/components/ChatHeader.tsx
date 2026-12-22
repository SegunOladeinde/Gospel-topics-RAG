"use client";
import type { Ref } from "react";
import { Menu } from "lucide-react";
import { AuthControls } from "./AuthControls";
import { DRAWER_ID } from "./Sidebar";
import { APP_NAME } from "@/lib/brand";

interface Props {
    onOpenChats: () => void;
    drawerOpen: boolean;
    // From 1024px the menu button and name only show while the sidebar is hidden.
    sidebarCollapsed: boolean;
    menuButtonRef?: Ref<HTMLButtonElement>;
}

export function ChatHeader({ onOpenChats, drawerOpen, sidebarCollapsed, menuButtonRef }: Props) {
    return (
        <header className="flex min-h-[60px] shrink-0 items-center gap-2 border-b border-rule px-3 sm:px-5 lg:border-b-0 lg:px-8 lg:pt-3">
            <button
                ref={menuButtonRef}
                type="button"
                onClick={onOpenChats}
                data-collapsed={sidebarCollapsed}
                aria-label="Open chats"
                aria-controls={DRAWER_ID}
                aria-expanded={drawerOpen}
                className="app-menu-button h-11 w-11 shrink-0 items-center justify-center rounded-md border border-rule text-ink hover:bg-paper-deep"
            >
                <Menu size={20} aria-hidden="true" />
            </button>
            <p data-collapsed={sidebarCollapsed} className="app-topbar-brand min-w-0 truncate font-serif text-[17px] font-[650] text-ink">
                {APP_NAME}
            </p>
            <div className="ml-auto">
                <AuthControls />
            </div>
        </header>
    );
}
