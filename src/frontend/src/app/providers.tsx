"use client";
import { ClerkProvider } from "@clerk/nextjs";
import { ThemeProvider, useTheme } from "next-themes";
import { APP_NAME } from "@/lib/brand";
import { clerkVariables } from "./theme";

// Clerk's modal follows the app's light or dark theme.
function ThemedClerk({ children }: { children: React.ReactNode }) {
    const { resolvedTheme } = useTheme();
    const variables = resolvedTheme === "dark" ? clerkVariables.dark : clerkVariables.light;
    return (
        <ClerkProvider
            localization={{
                signIn: { start: { title: `Sign in to ${APP_NAME}`, subtitle: "Keep your chats and get 7 AI answers a day" } },
                signUp: { start: { title: `Create your ${APP_NAME} account`, subtitle: "Keep your chats and get 7 AI answers a day" } },
            }}
            appearance={{
                variables,
                elements: {
                    // The modal's title in the reading face, like the rest of the app.
                    headerTitle: { fontFamily: "var(--font-literata), Georgia, serif", fontWeight: 650 },
                    card: { boxShadow: "none", border: `1px solid ${variables.colorBorder}` },
                },
            }}
        >
            {children}
        </ClerkProvider>
    );
}

export function Providers({ children }: { children: React.ReactNode }) {
    return (
        <ThemeProvider attribute="class" defaultTheme="light" enableSystem={false}>
            <ThemedClerk>{children}</ThemedClerk>
        </ThemeProvider>
    );
}
