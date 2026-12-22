import type { Metadata, Viewport } from "next";
import { Providers } from "./providers";
import { literata, sourceSans } from "./fonts";
import "./globals.css";

export const metadata: Metadata = {
  title: "Gospel Study Companion",
  description: "Gospel answers, footnoted from Church sources.",
};

// On phones the on-screen keyboard shrinks the layout instead of covering it,
// so the question box stays visible above it.
export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  interactiveWidget: "resizes-content",
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#EFE8D8" },
    { media: "(prefers-color-scheme: dark)", color: "#1E1B16" },
  ],
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${literata.variable} ${sourceSans.variable} antialiased`} suppressHydrationWarning>
      <body className="bg-paper font-sans text-ink" suppressHydrationWarning>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
