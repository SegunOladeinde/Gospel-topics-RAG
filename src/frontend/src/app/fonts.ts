// Fonts are downloaded at build time by next/font and served from this app,
// so the browser makes no request to Google Fonts.
import { Literata, Source_Sans_3 } from "next/font/google";

export const literata = Literata({
  subsets: ["latin"],
  style: ["normal", "italic"],
  axes: ["opsz"],
  variable: "--font-literata",
  display: "swap",
});

export const sourceSans = Source_Sans_3({
  subsets: ["latin"],
  variable: "--font-source-sans",
  display: "swap",
});
